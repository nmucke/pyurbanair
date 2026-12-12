"""PyTorch dataset over a pyurbanair `training_data/` split.

The training-data layout is documented in `docs/archive/training_data.md`. This
module exposes `TransitionDataset`, which flattens every trajectory in a
split into individual `(state_n, params_n, geometry) -> state_{n+K}`
training samples for one-step or K-step (pushforward-trick) neural
surrogate training, and `RolloutTransitionDataset`, which adds every
intermediate target `state_{n+1} … state_{n+K}`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import xarray as xr
from neural_surrogates.datasets._params import load_param_table
from neural_surrogates.sdf import normalize_sdf_mode
from neural_surrogates.sdf import sdf_features as compute_sdf_features
from torch.utils.data import Dataset, default_collate


def share_once(tensors: list[torch.Tensor]) -> list[torch.Tensor]:
    """Copy ``tensors`` into one shared-memory buffer and return views of it.

    A ``DataLoader`` worker moves every tensor it ships into shared memory
    first, unless it already lives there: the per-geometry masks and SDF
    features a dataset keeps for the whole run would otherwise leave one
    shared copy per worker of every geometry it served (15 workers x the
    realistic corpus's ~12 GB). Shared once here, before the workers start,
    every process ships handles to this one buffer. One buffer, not one per
    tensor, keeps it at one file descriptor per process. Values unchanged.
    """
    if not tensors:
        return tensors
    # Shared while still empty (untouched pages cost no memory), then filled.
    sizes = [t.numel() for t in tensors]
    flat = torch.empty(sum(sizes), dtype=tensors[0].dtype).share_memory_()
    return [part.view(t.shape).copy_(t) for part, t in zip(flat.split(sizes), tensors)]


def transition_collate(batch: list[dict]) -> dict:
    """Collate transition items, shipping the shared per-domain tensors once.

    Every item in a batch must carry the *same* geometry tensor, so the default
    collate would stack ``B`` identical copies and pin/transfer all of them to
    the GPU each step. Instead emit it once with a leading singleton dim:
    ``batch['geometry']`` becomes ``(1, *grid)`` rather than ``(B, *grid)``.
    Consumers index ``batch['geometry'][0]`` and broadcast (see
    ``BaseTraining._prepare_batch``), so this is a drop-in for the per-sample
    form with B-1 fewer copies.

    Sharing is checked by tensor *identity*: :class:`TransitionDataset` dedupes
    equal masks to one object at init, so any same-geometry batch passes -- a
    single-geometry split under plain shuffling exactly as before, and
    multi-geometry splits when batches are grouped per trajectory
    (:class:`~neural_surrogates.datasets.sampler.TrajectoryBatchSampler`). A
    mixed-geometry batch fails loud here rather than training against the wrong
    mask (or crashing later in ``default_collate`` when the grids differ too).

    The optional ``geom_features`` (SDF / ∇SDF channels) is shipped the same way
    -- once as ``(1, C, *grid)`` -- when the dataset was built with a
    non-``"none"`` ``sdf_features`` mode (``C`` set by that mode).
    """
    geometry = batch[0]["geometry"]
    for item in batch[1:]:
        if item["geometry"] is not geometry:
            raise ValueError(
                "transition_collate needs every item in a batch to share one "
                "geometry; this batch mixes trajectories with different "
                "geometries. Use TrajectoryBatchSampler (dataloader "
                "batch_sampler, group_by='trajectory') instead of plain "
                "shuffling for multi-geometry datasets."
            )
    shared = {"geometry"}
    has_features = "geom_features" in batch[0]
    if has_features:
        shared.add("geom_features")
    rest = [{k: v for k, v in item.items() if k not in shared} for item in batch]
    collated: dict[str, torch.Tensor] = default_collate(rest)
    collated["geometry"] = geometry.unsqueeze(0)
    if has_features:
        collated["geom_features"] = batch[0]["geom_features"].unsqueeze(0)
    return collated


class TransitionDataset(Dataset):
    """K-step training samples flattened across every trajectory in a split.

    ``pushforward_steps`` (``K``) selects the horizon: a trajectory with ``T``
    saved time steps contributes ``T - K`` samples, and the dataset length
    is the sum across all trajectories in ``<root>/state/<split>/``. With
    ``K=1`` each sample is a one-step transition pair (the original
    behavior); with ``K>1`` the trainer rolls the model forward through
    ``K-1`` no-grad steps starting at ``state_n`` and computes loss against
    ``state_next`` (Brandstetter et al.'s pushforward trick).

    ``num_history_steps`` (``H``) selects the *backward* window fed to the
    model: each sample stacks the ``H`` snapshots ``t-H+1 … t`` onto
    ``state_n``'s channel axis, so anchors start at ``t = H-1`` and a
    trajectory contributes ``T - K - (H-1)`` samples. ``H=1`` (the default)
    is the single-frame behaviour, byte for byte.

    Each item is a `dict` of `torch.Tensor`:

    - ``state_n``    — ``(H*C, *grid)``  velocity channels stacked from
      `state_vars` for the history window ``t-H+1 … t``, **oldest first**, so
      the snapshot at ``t`` is the last ``C`` channels. ``H=1`` gives the
      plain ``(C, *grid)`` snapshot at ``t``.
    - ``state_next`` — ``(C, *grid)``  the snapshot at trajectory time ``t + K``.
    - ``params_n``   — ``(K, P)``      parameter values at steps ``t, t+1, …, t+K-1``;
      scalar params are broadcast along time.
    - ``geometry``   — ``(*grid,)``    binary mask, `1` = fluid, `0` = obstacle
      (buildings + ground). The item's *trajectory's* mask; trajectories with
      equal masks share one tensor object (content-deduped at init), so a
      single-geometry split ships the same tensor for every item exactly as
      before.
    - ``geom_features`` — ``(C, *grid)``  SDF / ∇SDF channels, present only when
      built with a non-``"none"`` ``sdf_features`` mode (``C`` set by that mode);
      one tensor per *unique* mask (computed once at init, see
      :func:`neural_surrogates.sdf.sdf_features`); y-periodic with
      ``sdf_periodic_y``, for a model whose own SDF wraps in y.

    Trajectories may live on different spatial grids (the random-geometry
    training data gives every trajectory its own domain): the geometry, SDF
    features and state shapes are all per-trajectory. Batches must then group
    samples of a single trajectory — see
    :class:`~neural_surrogates.datasets.sampler.TrajectoryBatchSampler`; a
    single-geometry split needs no sampler and behaves byte-identically to the
    fixed-domain dataset.

    Geometry is sourced from each state file's ``geometry_var`` variable
    (``"blanking"`` by default — the per-cell obstacle indicator, inverted
    to match the requested convention; with or without a time dimension).
    When that variable is absent, the mask falls back to the cells where
    the stacked state is non-zero in that trajectory's first
    snapshot. The fallback only works for backends that write exact zeros
    inside obstacles (pylbm); uDALES fielddumps carry tiny non-zero
    values there, so uDALES datasets must ship ``blanking`` explicitly.

    Parameters are read from ``<param_root>/param/<split>/`` (``param_root``
    defaults to ``root_dir``), so the states can come from a re-chunked copy
    of the data that holds only ``state/``.

    State snapshots are read lazily from netCDF on each ``__getitem__``
    via ``xr.open_dataset(..., cache=cache).isel(time=...)`` so only the
    sample's own slices (the ``H`` history frames and ``t+K``) leave disk;
    intermediate ground-truth states are never read — the pushforward
    unroll feeds the model its own predictions instead. With
    ``cache=False`` (default) nothing accumulates between calls; with
    ``cache=True`` xarray keeps every already-read slice in memory, so
    after one epoch the visited trajectory endpoints are resident and
    later epochs hit RAM instead of disk. Per-trajectory parameter
    tensors are small and are kept in memory. Each process keeps one state
    file open (every visited one with ``cache=True``), so the cache is
    rebuilt independently in each ``DataLoader`` worker.
    """

    def __init__(
        self,
        root_dir: str | Path,
        split: str,
        state_vars: Sequence[str] = ("u", "v", "w"),
        param_vars: Sequence[str] | None = None,
        geometry_var: str | None = "blanking",
        cache: bool = False,
        dtype: torch.dtype = torch.float32,
        pushforward_steps: int = 1,
        num_history_steps: int = 1,
        sdf_features: bool | str = "none",
        sdf_clamp_cells: float = 32.0,
        sdf_periodic_y: bool = False,
        param_root: str | Path | None = None,
    ) -> None:
        if pushforward_steps < 1:
            raise ValueError(f"pushforward_steps must be >= 1, got {pushforward_steps}")
        if num_history_steps < 1:
            raise ValueError(f"num_history_steps must be >= 1, got {num_history_steps}")
        self.root = Path(root_dir)
        self.split = split
        self.state_vars = tuple(state_vars)
        self.geometry_var = geometry_var
        self.cache = cache
        self.dtype = dtype
        self.pushforward_steps = int(pushforward_steps)
        # ``num_history_steps`` (``H``) is the *backward* window: each sample
        # carries the H snapshots ``t-H+1 … t`` flattened into ``state_n``'s
        # channel axis (oldest first). ``H=1`` is the original single-frame
        # behaviour, byte for byte.
        self.num_history_steps = int(num_history_steps)
        # Optional SDF / ∇SDF geometry features (see neural_surrogates.sdf).
        # ``sdf_features`` selects which channels: "none" (off), "sdf" (clamped
        # SDF only), "grad" (unit-gradient only) or "both"; ``True``/``False``
        # are accepted as aliases for "both"/"none". Computed once at init from
        # the (single, shared) geometry mask and shipped once per batch like the
        # mask itself; "none" keeps items byte-identical to the pre-feature
        # dataset.
        self.sdf_feature_mode = normalize_sdf_mode(sdf_features)
        self.sdf_clamp_cells = float(sdf_clamp_cells)
        self.sdf_periodic_y = bool(sdf_periodic_y)

        state_dir = self.root / "state" / split
        param_dir = Path(param_root or root_dir) / "param" / split
        if not state_dir.is_dir():
            raise FileNotFoundError(f"missing state split dir: {state_dir}")
        if not param_dir.is_dir():
            raise FileNotFoundError(f"missing param split dir: {param_dir}")

        self._state_files: list[Path] = sorted(state_dir.glob("sample_*.nc"))
        param_files: list[Path] = sorted(param_dir.glob("sample_*.nc"))
        if not self._state_files:
            raise ValueError(f"split '{split}' is empty under {self.root}")
        if len(self._state_files) != len(param_files):
            raise ValueError(
                f"sample count mismatch in split '{split}': "
                f"{len(self._state_files)} state vs {len(param_files)} param"
            )

        self._params: list[torch.Tensor] = []
        # tuple(), not (): mypy narrows () to tuple[()] and then treats the
        # names-mismatch check below as unreachable.
        self.param_names: tuple[str, ...] = tuple()
        self._traj_lengths: list[int] = []

        for state_path, param_path in zip(self._state_files, param_files):
            t_len = self._read_time_length(state_path)
            params, names = self._load_params(param_path, t_len, param_vars)
            if not self.param_names:
                self.param_names = names
            elif names != self.param_names:
                raise ValueError(
                    f"param variable set differs between samples: "
                    f"{self.param_names} vs {names} (in {param_path})"
                )
            self._params.append(params)
            self._traj_lengths.append(t_len)

        # Build the flattened (trajectory, start-time) index for the initial
        # horizon. ``set_pushforward_steps`` rebuilds it whenever the horizon
        # changes (e.g. a training-time rollout-length curriculum).
        self._index: list[tuple[int, int]] = []
        self.set_pushforward_steps(self.pushforward_steps)

        # Per-trajectory geometry, content-deduped: `_geometries` holds one
        # tensor per *unique* mask and `_traj_geometry[traj]` indexes into it.
        # Equal masks share one object, which (a) keeps a single-geometry split
        # at exactly one mask in memory, and (b) lets `transition_collate` and
        # the trainer's device cache key on tensor identity. The (shape,
        # fluid-count) bucket key makes the dedup scan O(1) per file unless
        # masks genuinely collide.
        self._geometries: list[torch.Tensor] = []
        self._traj_geometry: list[int] = []
        buckets: dict[tuple, list[int]] = {}
        for state_path in self._state_files:
            geom = self._load_geometry(state_path)
            key = (tuple(geom.shape), int(geom.sum().item()))
            gi = next(
                (
                    i
                    for i in buckets.get(key, [])
                    if torch.equal(self._geometries[i], geom)
                ),
                None,
            )
            if gi is None:
                self._geometries.append(geom)
                gi = len(self._geometries) - 1
                buckets.setdefault(key, []).append(gi)
            self._traj_geometry.append(gi)
        # One EDT per *unique* geometry, at init (never per __getitem__ / per
        # step).
        self._geom_features: list[torch.Tensor] | None = (
            [
                compute_sdf_features(
                    g,
                    clamp_cells=self.sdf_clamp_cells,
                    mode=self.sdf_feature_mode,
                    periodic_y=self.sdf_periodic_y,
                )
                for g in self._geometries
            ]
            if self.sdf_feature_mode != "none"
            else None
        )
        self._geometries = share_once(self._geometries)
        if self._geom_features is not None:
            self._geom_features = share_once(self._geom_features)
        self._state_cache: dict[int, xr.Dataset] | None = None

    @property
    def sample_index(self) -> list[tuple[int, int]]:
        """Flat ``(trajectory, start-time)`` pair per sample (read-only).

        Rebuilt in place by :meth:`set_pushforward_steps`; batch samplers read
        it lazily at each ``__iter__`` so the curriculum propagates.
        """
        return self._index

    def geometry_for(self, traj: int) -> torch.Tensor:
        """Fluid mask ``(*grid,)`` of trajectory ``traj`` (shared when equal)."""
        return self._geometries[self._traj_geometry[traj]]

    def geom_features_for(self, traj: int) -> torch.Tensor | None:
        """SDF features ``(C, *grid)`` of trajectory ``traj`` (``C`` set by the
        feature mode); ``None`` when the dataset was built with
        ``sdf_features="none"``."""
        if self._geom_features is None:
            return None
        return self._geom_features[self._traj_geometry[traj]]

    def grid_shape(self, traj: int) -> tuple[int, ...]:
        """Spatial grid ``(nz, ny, nx)`` of trajectory ``traj``."""
        return tuple(self.geometry_for(traj).shape)

    def set_pushforward_steps(self, pushforward_steps: int) -> None:
        """Switch the rollout horizon ``K`` and rebuild the sample index.

        A trajectory with ``T`` saved steps contributes ``T - K - (H-1)``
        samples (``H`` = ``num_history_steps``, held fixed here), so
        changing ``K`` changes both which targets are produced and how many
        samples the split has. Used by the trainer to ramp the horizon up over
        epochs (the pushforward curriculum). When a ``DataLoader`` uses worker
        processes, the new horizon reaches them on the next epoch's re-fork
        (see ``__getstate__``); call this before iterating the loader.
        """
        k = int(pushforward_steps)
        if k < 1:
            raise ValueError(f"pushforward_steps must be >= 1, got {k}")
        h = self.num_history_steps
        for state_path, t_len in zip(self._state_files, self._traj_lengths):
            if t_len < k + h:
                raise ValueError(
                    f"trajectory {state_path.name} has {t_len} time steps; "
                    f"need at least pushforward_steps + num_history_steps = "
                    f"{k + h} (pushforward_steps={k}, num_history_steps={h})"
                )
        self.pushforward_steps = k
        # Anchors start at ``t = H-1`` so every sample has a full backward
        # window; the horizon still cuts ``K`` steps off the end.
        self._index = [
            (traj, t)
            for traj, t_len in enumerate(self._traj_lengths)
            for t in range(h - 1, t_len - k)
        ]

    @staticmethod
    def _read_time_length(state_path: Path) -> int:
        with xr.open_dataset(state_path) as ds:
            return int(ds.sizes["time"])

    def _load_params(
        self,
        param_path: Path,
        t_len: int,
        param_vars: Sequence[str] | None,
    ) -> tuple[torch.Tensor, tuple[str, ...]]:
        """``(T, P)`` param table + resolved names; see
        :func:`neural_surrogates.datasets._params.load_param_table` (the shared
        reader this delegates to)."""
        return load_param_table(param_path, t_len, param_vars, self.dtype)

    def _load_geometry(self, state_path: Path) -> torch.Tensor:
        with xr.open_dataset(state_path) as ds:
            if self.geometry_var is not None and self.geometry_var in ds.data_vars:
                da = ds[self.geometry_var]
                # pylbm stores the obstacle indicator per time step; pyudales
                # datasets store it once, without a time dimension.
                if "time" in da.dims:
                    da = da.isel(time=0)
                obstacle = np.asarray(da.values, dtype=np.float64)
                return torch.from_numpy(1.0 - obstacle).to(self.dtype)
            channels = [np.asarray(ds[v].isel(time=0).values) for v in self.state_vars]
        stacked = np.stack(channels, axis=0)
        nonzero = torch.from_numpy(stacked).ne(0).any(dim=0)
        return nonzero.to(self.dtype)

    def _get_state_ds(self, traj: int) -> xr.Dataset:
        if self._state_cache is None:
            self._state_cache = {}
        ds = self._state_cache.get(traj)
        if ds is None:
            # Each open file holds its netCDF chunk caches (~0.1-0.2 GB on the
            # realistic corpus) and batches come shuffled across trajectories,
            # so keeping every visited file open exhausts worker RAM mid-epoch.
            # One open file per worker, as in SnapshotDataset, unless `cache`
            # asks to keep the read data in memory.
            if not self.cache:
                for old_ds in self._state_cache.values():
                    old_ds.close()
                self._state_cache.clear()
            ds = xr.open_dataset(self._state_files[traj], cache=self.cache)
            self._state_cache[traj] = ds
        return ds

    def __getstate__(self) -> dict:
        """Drop the open-file cache before pickling so each `DataLoader`
        worker rebuilds it lazily against its own file descriptors.
        """
        state = self.__dict__.copy()
        state["_state_cache"] = None
        return state

    def __len__(self) -> int:
        return len(self._index)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        traj, t = self._index[idx]
        K = self.pushforward_steps
        H = self.num_history_steps
        ds = self._get_state_ds(traj)
        # One read for the whole sample: the H history frames t-H+1 … t
        # (oldest first) followed by the target frame at t+K.
        snap = ds.isel(time=list(range(t - H + 1, t + 1)) + [t + K])
        channels = np.stack(
            [np.asarray(snap[v].values) for v in self.state_vars], axis=1
        )
        frames = torch.from_numpy(channels).to(self.dtype)
        item = {
            # (H*C, *grid): history flattened onto the channel axis, oldest
            # first, so the frame at t is the last C channels. At H=1 this is
            # the plain (C, *grid) snapshot as before.
            "state_n": frames[:H].flatten(0, 1),
            "state_next": frames[H],
            "params_n": self._params[traj][t : t + K],
            "geometry": self.geometry_for(traj),
        }
        features = self.geom_features_for(traj)
        if features is not None:
            item["geom_features"] = features
        return item


class RolloutTransitionDataset(TransitionDataset):
    """A :class:`TransitionDataset` whose items also carry every intermediate
    target, for losses on each step of a K-step rollout (``Trainer``'s
    ``rollout_loss="sum"``, the baselines' SSRollingUrbanNet).

    Each item adds ``state_targets`` ``(K, C, *grid)``: the snapshots at
    ``t+1 … t+K``. ``state_next`` stays the last of them, and every other key
    is unchanged; ``transition_collate`` stacks the new key to
    ``(B, K, C, *grid)``. The history and the targets come from one read of
    the ``H + K`` frames ``t-H+1 … t+K`` (against ``H + 1`` for the parent).
    """

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        traj, t = self._index[idx]
        K = self.pushforward_steps
        H = self.num_history_steps
        snap = self._get_state_ds(traj).isel(time=slice(t - H + 1, t + K + 1))
        channels = np.stack(
            [np.asarray(snap[v].values) for v in self.state_vars], axis=1
        )
        frames = torch.from_numpy(channels).to(self.dtype)
        item = {
            "state_n": frames[:H].flatten(0, 1),
            "state_next": frames[-1],
            "state_targets": frames[H:],
            "params_n": self._params[traj][t : t + K],
            "geometry": self.geometry_for(traj),
        }
        features = self.geom_features_for(traj)
        if features is not None:
            item["geom_features"] = features
        return item
