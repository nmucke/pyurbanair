"""PyTorch datasets over a pyurbanair ``training_data/`` split.

The training-data layout is documented in ``docs/archive/training_data.md``. Two
datasets read the same on-disk split:

* :class:`TransitionDataset` -- flattens every trajectory into full-field
  ``(state_n, params_n, geometry) -> state_{n+K}`` one-step / K-step
  (pushforward-trick) samples; :class:`RolloutTransitionDataset` adds every
  intermediate target ``state_{n+1} … state_{n+K}``.
* :class:`SnapshotDataset` -- single time slices (no next-step target, no
  params) for SCALES autoencoder pre-training.
* :class:`SnapshotHistoryDataset` -- single time slices plus the ``(Hp, P)``
  parameter history ending at each snapshot, for the conditional latent
  generator (generative spin-up).
* :class:`LatentCacheDataset` -- the same samples served as the frozen
  encoder's cached raw latents (built by :func:`prepare_latent_cache`).

:class:`TrajectoryBatchSampler` batches multi-geometry splits (one trajectory
-- one grid/geometry -- per batch) with an optional per-batch cell budget.
"""

from scales.datasets.latent_cache import (
    LatentCacheDataset,
    load_latent_stats,
    prepare_latent_cache,
)
from scales.datasets.sampler import TrajectoryBatchSampler
from scales.datasets.snapshot import SnapshotDataset, snapshot_collate
from scales.datasets.snapshot_history import (
    SnapshotHistoryDataset,
    snapshot_history_collate,
)
from scales.datasets.transition import RolloutTransitionDataset, TransitionDataset

__all__ = [
    "TransitionDataset",
    "RolloutTransitionDataset",
    "TrajectoryBatchSampler",
    "SnapshotDataset",
    "snapshot_collate",
    "SnapshotHistoryDataset",
    "snapshot_history_collate",
    "LatentCacheDataset",
    "prepare_latent_cache",
    "load_latent_stats",
]
