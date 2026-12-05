"""Recipe training of the protocol 2.0.0 learned arms (the D2/D3 reference trainer).

``RecipeTrainer`` extends the shared ``Trainer`` (truncated BPTT, AdamW, checkpoints,
resume at batch boundaries) with:

* the recipe stream law: training batches from ``v2_train_seed_<seed>``, ``burn_in``
  unscored events before the scored window (no gradient), and, for a recipe with
  ``keys``, a key count K drawn per batch from the ``key_count`` substream;
* checkpoint choice on the natural ``v2_validation_long`` streams: ``best.pt`` holds the
  maximum final-quarter stable accuracy (ties: earliest step), checked at
  ``recipe.val_steps(checkpoint_checks)``.

Compared with the D3 trainer, only the namespaces (2.0.0 master seed, ``v2_`` splits)
and the number of checkpoint-validation streams differ, and the 512-event NLL log
(``best_nll512.pt``), which never chose a checkpoint, is gone.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from sediment import SCHEMA_VERSION
from sediment.config import (
    EnvironmentConfig,
    TrainingConfig,
    canonical_json,
    sha256_hex,
)
from sediment.data.events import EpisodeData
from sediment.data.generator import generate_episode
from sediment.io import append_jsonl_atomic
from sediment.models import build_model_for_env
from sediment.protocol2.config import Protocol2Config, Recipe
from sediment.protocol2.design import Arm
from sediment.rng import numpy_generator, train_episode_index
from sediment.train import (
    DONE_SENTINEL,
    VALIDATION_METRICS,
    Trainer,
    TrainResult,
    evaluate_validation,
    final_quarter_window,
    load_checkpoint,
)

KEY_COUNT_SOURCE = "key_count"
_PARTIAL = ("checkpoints/initial.pt", "checkpoints/best.pt", "checkpoints/final.pt", "train_metrics.jsonl", VALIDATION_METRICS)


@dataclass(frozen=True)
class TrainingView:
    """What ``Trainer`` reads from a configuration, for one recipe."""

    training: TrainingConfig
    main_environment: EnvironmentConfig
    master_seed: int
    protocol_version: str
    recipe_hash: str
    development: bool = False

    def config_hash(self) -> str:
        return self.recipe_hash


def recipe_hash(config: Protocol2Config, recipe: Recipe) -> str:
    """The ``config_hash`` written into every checkpoint of ``recipe``."""
    return sha256_hex(canonical_json({"config": config.config_hash(), "recipe": recipe.to_dict()}))


class RecipeTrainer(Trainer):
    def __init__(self, config: Protocol2Config, arm: Arm, seed: int, out_dir: str | Path, *,
                 val_episodes: Sequence[EpisodeData], source: Mapping[str, Any]) -> None:
        self.recipe = config.recipes[arm.recipe]
        view = TrainingView(config.training_config(self.recipe), config.main_environment, config.master_seed,
                            config.protocol_version, recipe_hash(config, self.recipe))
        super().__init__(view, arm.method_id, seed, out_dir, device="cpu", lr=arm.lr, val_episodes=val_episodes,
                         source=source, params=dict(arm.params) or None)
        self.split = config.train_split(seed)
        self.burn_in = self.recipe.burn_in
        self.val_window = final_quarter_window(val_episodes[0].length)
        self.best_long: tuple[float, int] | None = None

    def batch_episodes(self, batch_idx: int) -> list[EpisodeData]:
        env = self.env
        if self.recipe.keys is not None:
            rng = numpy_generator(self.config.master_seed, self.split, KEY_COUNT_SOURCE, str(batch_idx), "batch_length")
            K = int(self.recipe.keys[int(rng.integers(0, len(self.recipe.keys)))])
            if K != env.K:
                env = dataclasses.replace(env, name=f"{env.name}_k{K}", K=K)
        lengths = self.training.train_lengths
        rng = numpy_generator(self.config.master_seed, self.split, env.name, str(batch_idx), "batch_length")
        length = int(lengths[int(rng.integers(0, len(lengths)))]) + self.burn_in
        return [generate_episode(env, length, master_seed=self.config.master_seed, split=self.split,
                                 episode_index=train_episode_index(batch_idx, s)) for s in range(self.training.batch_size)]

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
        scores = evaluate_validation(self.model, self.val_collated, self.device, window=self.val_window)
        acc, nll = scores["stable_accuracy_macro"], scores["stable_nll_macro"]
        if acc is None or nll is None or not math.isfinite(nll):
            raise FloatingPointError(f"non-finite validation score at step {p.step}: accuracy {acc}, nll {nll}")
        is_best = self.best_long is None or acc > self.best_long[0]
        if is_best:
            self.best_long = (acc, p.step)
            # ``best_step``/``best_val_nll`` of the shared progress record the chosen checkpoint.
            p.best_step, p.best_val_nll = p.step, nll
        append_jsonl_atomic(self.path(VALIDATION_METRICS), [{
            "schema_version": SCHEMA_VERSION, "method_id": self.method_id, "config_id": self.config_id, "seed": self.seed,
            "recipe": self.recipe.name, "step": p.step, "batch_idx": p.batch_idx, "val_manifest_hash": self.val_manifest_hash,
            "is_best": is_best, "val_long_stable_accuracy_macro": acc, "val_long_stable_nll_macro": nll,
            "val_long_current_accuracy_macro": scores["current_accuracy_macro"],
        }])
        if is_best:
            self._save("best")


def train_arm(config: Protocol2Config, arm: Arm, seed: int, out_dir: str | Path, *, val_episodes: Sequence[EpisodeData],
              source: Mapping[str, Any]) -> tuple[RecipeTrainer, TrainResult]:
    """Train one unit idempotently: a finished unit is returned unchanged, an interrupted
    one resumes at its last batch boundary, and one that never finished a batch restarts
    after its deterministic partial outputs are removed."""
    out_dir = Path(out_dir)
    trainer = RecipeTrainer(config, arm, seed, out_dir, val_episodes=val_episodes, source=source)
    if (out_dir / DONE_SENTINEL).exists():
        return trainer, trainer.run()
    if (out_dir / "checkpoints" / "last.pt").exists():
        return trainer, trainer.run(resume_from=out_dir / "checkpoints" / "last.pt")
    for name in _PARTIAL:
        if (out_dir / name).exists():
            (out_dir / name).unlink()
    return trainer, trainer.run()


def load_arm_model(config: Protocol2Config, arm: Arm, seed: int, path: str | Path, env: EnvironmentConfig):
    """``best.pt`` of a unit as a frozen model for ``env``, checked against the recipe
    (configuration hash, recipe, seed, learning rate). The learned gates do not depend
    on K or d_k, so one checkpoint runs at every load."""
    recipe = config.recipes[arm.recipe]
    ckpt = load_checkpoint(path, method_id=arm.method_id, config_id=arm.config_id(config))
    lr = arm.lr if arm.lr is not None else config.training.lr
    problems = [k for k, ok in (("seed", ckpt["seed"] == seed), ("config_hash", ckpt["config_hash"] == recipe_hash(config, recipe)),
                                ("recipe", canonical_json(ckpt.get("recipe")) == canonical_json(recipe.to_dict())),
                                ("lr", ckpt["lr"] == lr)) if not ok]
    if problems:
        raise RuntimeError(f"{path}: checkpoint does not match {arm.name(config)} seed {seed}: {problems}")
    model = build_model_for_env(arm.method_id, env, seed=seed, params=dict(arm.params) or None)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, ckpt


__all__ = ["RecipeTrainer", "TrainingView", "load_arm_model", "recipe_hash", "train_arm"]
