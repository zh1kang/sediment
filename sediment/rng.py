"""Deterministic, collision-resistant seed derivation.

Seeds are BLAKE2b-128 digests of ``master_seed|split|env_name|episode_index|component``.
Python's randomized ``hash()`` is never used. Fields may not contain the ``|``
separator, so distinct field tuples always produce distinct preimages.
"""

from __future__ import annotations

import hashlib
import re
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import torch

STATISTICS_SEED = 20260101

# Per-episode substreams. None depend on the requested horizon, so a short stream is
# always the exact prefix of a longer stream with the same seed.
EPISODE_SUBSTREAMS: tuple[str, ...] = (
    "codebook",          # primary [K, d_k] key codebook
    "codebook_wide",     # independent second codebook for delta_wide
    "init_values",       # initial stable values
    "warmup_perm",       # two independent warm-up permutations
    "visitation_ranks",  # rank permutation for zipf visitation
    "key_select",        # observation (and diagnostic distractor) key selection
    "transition",        # transition category and replacement values
    "duration",          # temporary durations
    "query",             # query emission, key, and kind
    "noise",             # reserved for optional observation noise (unused by default)
    "design",            # scripted choices of diagnostic suites (designated key, values)
)
# Per-batch substreams of the training stream.
BATCH_SUBSTREAMS: tuple[str, ...] = ("batch_length",)
SUBSTREAMS: frozenset[str] = frozenset(EPISODE_SUBSTREAMS + BATCH_SUBSTREAMS)

_TRAIN_SPLIT = re.compile(r"^(dev_|v2_)?train_seed_(\d+)$")
# Training namespace prefix of the development protocol: its streams never coincide with
# the training streams of a registered confirmatory seed.
DEVELOPMENT_TRAIN_PREFIX = "dev_"
# Prefix of every split namespace of protocol 2.0.0 (training, validation, test). No
# protocol 1.x or development namespace starts with it.
PROTOCOL2_PREFIX = "v2_"


def _field(value: object, what: str) -> str:
    text = str(value)
    if not text or "|" in text:
        raise ValueError(f"{what} must be non-empty and must not contain '|': {text!r}")
    return text


def seed_preimage(master_seed: int, split: str, env_name: str, episode_index: int | str, component: str) -> str:
    if isinstance(master_seed, bool) or not isinstance(master_seed, int) or master_seed < 0:
        raise ValueError(f"master_seed must be a non-negative int, got {master_seed!r}")
    if isinstance(episode_index, bool) or not isinstance(episode_index, (int, str)):
        raise ValueError(f"episode_index must be int or str, got {episode_index!r}")
    if component not in SUBSTREAMS:
        raise ValueError(f"unknown RNG component {component!r}; registered: {sorted(SUBSTREAMS)}")
    parts = (
        str(master_seed),
        _field(split, "split"),
        _field(env_name, "env_name"),
        _field(episode_index, "episode_index"),
        component,
    )
    return "|".join(parts)


def derive_seed_bytes(master_seed: int, split: str, env_name: str, episode_index: int | str, component: str) -> bytes:
    preimage = seed_preimage(master_seed, split, env_name, episode_index, component)
    return hashlib.blake2b(preimage.encode("utf-8"), digest_size=16).digest()


def derive_seed(master_seed: int, split: str, env_name: str, episode_index: int | str, component: str) -> int:
    """128-bit integer seed."""
    return int.from_bytes(derive_seed_bytes(master_seed, split, env_name, episode_index, component), "little")


def numpy_generator(
    master_seed: int, split: str, env_name: str, episode_index: int | str, component: str
) -> np.random.Generator:
    seed = derive_seed(master_seed, split, env_name, episode_index, component)
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(seed)))


def torch_generator(
    master_seed: int, split: str, env_name: str, episode_index: int | str, component: str
) -> "torch.Generator":
    import torch

    digest = derive_seed_bytes(master_seed, split, env_name, episode_index, component)
    return torch.Generator().manual_seed(int.from_bytes(digest[:8], "little") % (2**63 - 1))


def train_split_name(train_seed: int, *, development: bool = False) -> str:
    """Training namespace shared by every learned model with this training seed;
    ``development=True`` gives the separate namespace of the development protocol."""
    if isinstance(train_seed, bool) or not isinstance(train_seed, int) or train_seed < 0:
        raise ValueError(f"train_seed must be a non-negative int, got {train_seed!r}")
    return f"{DEVELOPMENT_TRAIN_PREFIX if development else ''}train_seed_{train_seed}"


def development_split_name(stage: str, purpose: str) -> str:
    """Evaluation namespace ``dev_<stage>_<purpose>`` of a development stage (for
    example ``dev_d3_eval``). Registered protocols name no split with the ``dev_``
    prefix, so these streams never coincide with a registered or protected split."""
    for name, value in (("stage", stage), ("purpose", purpose)):
        if not re.fullmatch(r"[a-z0-9]+(_[a-z0-9]+)*", value):
            raise ValueError(f"{name} must be lower-case words joined by '_', got {value!r}")
    split = f"{DEVELOPMENT_TRAIN_PREFIX}{stage}_{purpose}"
    if is_train_split(split):
        raise ValueError(f"{split!r} is a training namespace")
    return split


def is_development_split(split: str) -> bool:
    """A development training or evaluation namespace (``dev_`` prefix)."""
    return split.startswith(DEVELOPMENT_TRAIN_PREFIX)


def train_episode_index(batch_idx: int, slot_idx: int) -> str:
    """Collision-free training episode index ``"{batch_idx}:{slot_idx}"``."""
    for name, value in (("batch_idx", batch_idx), ("slot_idx", slot_idx)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"{name} must be a non-negative int, got {value!r}")
    return f"{batch_idx}:{slot_idx}"


def is_train_split(split: str) -> bool:
    return _TRAIN_SPLIT.match(split) is not None


def is_development_train_split(split: str) -> bool:
    match = _TRAIN_SPLIT.match(split)
    return match is not None and match.group(1) == DEVELOPMENT_TRAIN_PREFIX


def protocol2_split_name(purpose: str) -> str:
    """Split namespace ``v2_<purpose>`` of protocol 2.0.0 (for example ``v2_confirm_test``
    or ``v2_train_seed_211``)."""
    if not re.fullmatch(r"[a-z0-9]+(_[a-z0-9]+)*", purpose):
        raise ValueError(f"purpose must be lower-case words joined by '_', got {purpose!r}")
    return f"{PROTOCOL2_PREFIX}{purpose}"


class EpisodeStreams:
    """Lazily constructed, independent per-episode substreams."""

    def __init__(self, master_seed: int, split: str, env_name: str, episode_index: int | str) -> None:
        # Validate the shared fields once; the component is checked per call.
        seed_preimage(master_seed, split, env_name, episode_index, EPISODE_SUBSTREAMS[0])
        self.master_seed = master_seed
        self.split = split
        self.env_name = env_name
        self.episode_index = episode_index

    def rng(self, component: str) -> np.random.Generator:
        if component not in EPISODE_SUBSTREAMS:
            raise ValueError(f"{component!r} is not a per-episode substream")
        return numpy_generator(self.master_seed, self.split, self.env_name, self.episode_index, component)

    def seeds(self) -> dict[str, str]:
        """Hex digests of every per-episode substream seed (for manifests)."""
        return {
            c: derive_seed_bytes(self.master_seed, self.split, self.env_name, self.episode_index, c).hex()
            for c in EPISODE_SUBSTREAMS
        }
