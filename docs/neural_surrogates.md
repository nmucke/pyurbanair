# Neural surrogates

Learned surrogates of the CFD forward models: training-data generation →
on-disk layout → PyTorch datasets → architectures → training → evaluation →
use as a forward model in the DA scripts. Read
[codebase_guide.md](codebase_guide.md) first for the forward-model / ensemble
abstractions referenced below. The library is
[libs/neural-surrogates/src/neural_surrogates](../libs/neural-surrogates/src/neural_surrogates/);
the scripts and configs are:

| Step | Script | Config (`configs/`) |
|---|---|---|
| Generate training data | [scripts/surrogate/generate_data.py](../scripts/surrogate/generate_data.py) | `surrogate/generate_data.yaml`, `params/surrogate_training_data.yaml` |
| Train | [scripts/surrogate/train.py](../scripts/surrogate/train.py) `--config-name surrogate/<config>` | `surrogate/{train_stepper,train_autoencoder,train_dft,finetune_stepper,finetune_dft,continue_dft,train_latent_generator,finetune_latent_generator}.yaml`, each on top of `surrogate/training.yaml`; stepper architectures in `surrogate/architectures.yaml` |
| Evaluate | `scripts/surrogate/evaluate_{stepper,autoencoder,latent_generator,latent_generator_ensemble}.py`, `compare_autoencoders.py`, `compare_latent_generator_ensembles.py` | `surrogate/eval.yaml`, one block per script |
| Assimilate with it | `scripts/run_{smoother,filtering,hybrid}.py model@assim_model=neural_surrogate` | `model/neural_surrogate.yaml` |

Each script's module docstring lists its options and outputs. `train.py` builds
the datasets and model for the config's `task` in
[scripts/utils/tasks.py](../scripts/utils/tasks.py) and writes
`<paths.weights_dir>/<name>/` (`model_weights/` by default); training data
lives under `<paths.training_data_dir>/` (`training_data/`). SLURM wrappers are
in [job_scripts.md](job_scripts.md).

Parts: training data (A), data loading (B), next-step architectures and
training (C), the surrogate as a forward model (D), domain decomposition (E),
LoRA fine-tuning (F), Tadpole autoencoder pre-training (G), AE → time-stepper
(H) and generative spin-up by latent flow matching (I).

---

## Part A — Training-data generation

### 1. What the script produces

[scripts/surrogate/generate_data.py](../scripts/surrogate/generate_data.py)
runs one simulation per sample, each with its own sampled inflow trajectory,
and writes a `train` / `val` / `test` split to `paths.results_dir` =
`<paths.training_data_dir>/<model.name>_<data.geometry.name>/`:

```
training_data/<model>_<name>/
├── config.yaml                              resolved config of the run
├── state/{train,val,test}/sample_XXXX.nc    the field on cell centres + `blanking` (1 = building)
└── param/{train,val,test}/sample_XXXX.nc    the parameters at the state times
```

Every state file has a parameter file at the same relative path under
`param/`: the time-varying parameters linearly interpolated onto the state's
output times, scalar parameters (pyudales `pressure_gradient_magnitude`) kept
as scalars.

**Parameter time convention.** A network step from frame `t` to `t+1` is
driven by the parameters at its start, the time of frame `t`: training pairs
frame `t` with param row `t`, and inference
(`NeuralSurrogateForwardModel._param_schedule`) interpolates the parameters
onto `k · tf` for step `k` (#164). This needs the frames stamped at their
physical times, `tf … T`. Compatible corpora are those whose state `time`
starts at `output_frequency`: pylbm, PALM and spun-up uDALES corpora generated
after #163, and uDALES corpora without spin-up of any version. pylbm, PALM and
spun-up uDALES corpora from before #163 start at `time = 0`; their param row
`t` is one `tf` before the step's start, and models trained on them see a
one-`tf` offset at inference.

State files carry the attrs `geometry` (the STL stem, or the case
name) and `spinup_time_s` (the spin-up actually used). `data.save_vars` lists
the time-varying variables kept; time-independent ones such as `blanking` are
always kept.

**Grid collocation.** pyudales solves on a staggered C-grid (`u@xm`,
`v@ym`, `w@zm`); before saving, each state is linearly interpolated to cell
centres (`xt`, `yt`, `zt`) by
`pyudales.utils.grid_utils.interpolate_grid` so all channels share one
regular grid, and its `blanking` mask is rebuilt from uDALES's `solid_c.txt`
(uDALES leaves small non-zero velocities inside buildings, so the mask cannot
be recovered from the field). pylbm output is already cell-centred.

### 2. Config and geometry modes

[configs/surrogate/generate_data.yaml](../configs/surrogate/generate_data.yaml)
composes like `forward.yaml` (`/common`, `/case`, `/params`, `/model`) with a
`time` block for one trajectory (`simulation_time`, `output_frequency`,
`spinup_time`, `seconds_per_knot`; it overrides the case's window times) and a
`data` block:

| Key | Purpose |
|---|---|
| `num_train` / `num_val` / `num_test` | samples per split |
| `seed` | geometry split, parameter draws and uDALES inlet-turbulence seeds |
| `save_vars` | time-varying variables written (default `[u, v, w]`) |
| `pressure_gradient_magnitude` | constant forcing added for backends whose parameter schema has it (pyudales) |
| `adaptive_spinup` | `enabled`, `fill_times`, `max_spinup_time` (§3) |
| `state_encoding` | NetCDF encoding of the state files: `zlib`/`complevel` on every variable, `least_significant_digit` (lossy) on float variables only |
| `sharding` | `num_shards`, `shard_index` (§3) |
| `geometry` | `mode` (`fixed` \| `random`), the pool `source` with its `stl_dir` / `case_dir`, the output-name suffix `name`, and the random-mode grid: `resolution`, `upstream_padding`, `downstream_padding`, `lateral_padding`, `z_size` (metres) |

- **`mode: fixed`** — every sample runs on the case geometry and grid
  (`case=`); set `data.geometry.name=${case_name}` so the output folder is
  named after the case.
- **`mode: random`** (default) — every sample runs on a building layout from
  the STL pool in `stl_dir` (made by `scripts/tools/rasters_to_stl.py`), with
  the uDALES/PALM templates from `case_dir`. Val and test each get
  `num_val` / `num_test` distinct held-out geometries (one sample each); train
  cycles through the remaining ones when it needs more samples than
  geometries.

```bash
# random layouts from the realistic UrbanTALES pool, uDALES (the defaults)
pixi run -e dev python scripts/surrogate/generate_data.py
# the case geometry for every sample
pixi run -e dev python scripts/surrogate/generate_data.py model=pylbm case=barcelona \
    data.geometry.mode=fixed 'data.geometry.name=${case_name}'
# another pool, resolution and backend
pixi run -e dev python scripts/surrogate/generate_data.py model=pypalm \
    data.geometry.source=idealized data.geometry.resolution=2.0 data.geometry.z_size=64.0
```

### 3. How samples run

- **Per-geometry grid (random mode).** Each layout's physical size comes from
  the pool's `manifest.csv` (mesh bounds as fallback, which under-span the
  domain when the outer buildings sit inset from its edges). At `resolution`,
  the domain adds `upstream_padding` in front of the mesh, `downstream_padding`
  behind it and `lateral_padding` on both sides (each rounded up to whole
  cells), then rounds `nx` and `ny` up to multiples of 16: the x slack goes
  behind the mesh, the y slack is split over both sides (an odd cell at the
  far side). The domain window moves, not the mesh, so lower `bounds` go
  negative. `nz = z_size / resolution` (keep it a multiple of 16); layouts as
  tall as `z_size` are skipped.
- **One prepared model per geometry.** Samples on the same geometry run one
  after the other on one model, built and prepared once in a fresh scratch dir
  `<paths.experiment_dir>/data_<name>` (stale solver output from another grid
  is the classic uDALES fielddump trap). For pyudales the script copies the
  case template with `stl_file` rewritten in every `namoptions.*` and sets
  `precomputed_geom_dir=None`; pylbm and pypalm get `stl_path` (pypalm also
  `case_dir`). Samples on one uDALES model get distinct inlet-turbulence seeds
  (`seed * 100003 + member`).
- **Adaptive spin-up.** `time.spinup_time` is a floor. With
  `adaptive_spinup.enabled` the spin-up of a geometry is
  `fill_times * Lx / u_slow`, where `u_slow = 0.8 * U * max(cos θ, 0.1)` is the
  slowest initial streamwise inflow over that geometry's samples, rounded up
  to a whole `output_frequency` and clamped to
  `[spinup_time, max_spinup_time]`. It matters on the uDALES turbulent-inlet
  path, where the interior starts at rest and fills from the inlet face alone
  (see [pyudales.md](pyudales.md)). In fixed mode all samples share one
  geometry, hence one spin-up.
- **Resumable and shardable.** Both files of a sample are written atomically
  (hidden temp name, then rename; the parameters last) and a sample whose two
  files exist is skipped, so rerunning after a crash or with a larger
  `num_train` only runs what is missing. `data.sharding` splits the geometry
  groups between independent jobs (group `k` runs on shard
  `k % num_shards`); the split and the parameters are deterministic in the
  config, so every shard plans the same corpus. A failing geometry is logged
  and skipped, and the job raises at the end naming the failed geometries. On
  SLURM, submit one `surrogate_generate_data.slurm` per shard
  ([job_scripts.md](job_scripts.md)).
- **`ncpu` must divide every `nx`** for pypalm/pyudales (slab decomposition).
  Pool `nx` are multiples of 16, so `ncpu` ∈ {1, 2, 4, 8, 16} always works.

### 3a. Seed ensembles of an existing corpus

`data.seed_ensemble` (uDALES only; preset
[configs/surrogate/generate_seed_ensemble.yaml](../configs/surrogate/generate_seed_ensemble.yaml))
makes many spun-up states per geometry, to compare a generative model's
samples with the solver's spread at fixed forcing. Every member reruns one
sample of the corpus at `reference_dir` (its `split`, all or `samples`) from a
cold start, with the sample's geometry and grid (`geometries.csv`), spin-up
(`spinup_time_s`) and parameter file, and keeps the one frame
`output_frequency` after the spin-up: the reference's first frame. Only the
seeds named in `vary` change between members:

- `initial_condition`: `&RUN irandom`, the seed of uDALES's ±`randu` noise on
  the initial velocity (otherwise 43 in every run);
- `inlet_turbulence`: the synthetic inlet seed.

Both are digests of (`seed`, sample, member), so member *m* of one sample does
not share its seeds with member *m* of another.

Member 0 keeps the reference's seeds (`irandom` 43, the inlet seed derived
from `experiment_name`), so it reproduces the reference frame up to round-off.
Each member resets the solver clock, so all start on the reference's first
inlet record. The preset pins the settings `pyudales_realistic` was generated
with where today's defaults differ (`sgs_constant` 0.24, inlet length scales
48/24/24 m, interior nudging, no outflow buffer, `model_discrepancy` off).
Output: `state/sample_XXXX/member_YYYY.nc` (one frame, seeds in the attrs) and
the matching `param/sample_XXXX/member_YYYY.nc`. Sharding runs every
`num_shards`-th (sample, member) pair; `surrogate_generate_seed_ensemble.slurm`
is a SLURM array over them ([job_scripts.md](job_scripts.md)).

**About `training_data/pyudales_realistic_seed_ensemble`** (2026-10): it was
made by an older version of this code. Its `irandom` takes the same 63 values
in every sample, and its inlet seed is the member index. The seeds are still
unique within each sample, and member *m* of one geometry is uncorrelated with
member *m* of another. Its member 0 does **not** reproduce the reference frame
0 (fluid RMS difference in u 0.02–0.72 m/s, 3–53 % of the distance between two
members), although the solver is deterministic, so some setting differs from
the corpus run. Members are labelled t = 5 s with the t = 5 s parameter row,
while the reference labels the same frame t = 0 with row 0 (at most 0.55° and
0.02 m/s apart). sample_0004 lacks member 59 and sample_0006 member 40. The
§39a evaluation conditions on `params_hist_for(traj, 0)` and only reports the
member-0 difference.

### 4. The parameter sampler

[configs/params/surrogate_training_data.yaml](../configs/params/surrogate_training_data.yaml)
selects
[`pyurbanair.training_data.UniformExternalAR2Sampler`](../src/pyurbanair/training_data/samplers.py):

```yaml
_target_: pyurbanair.training_data.UniformExternalAR2Sampler
_convert_: all
ensemble_size: 1                       # set to the number of samples by the script
external:
  inflow_angle:
    mean: {min: -45.0, max: 45.0}      # uniform per sample
    std: 15.0                          # fixed; use {min, max} to sample
  velocity_magnitude:
    mean: {min: 5.0, max: 10.0}
    std: 0.5
time_series:
  correlation_length: 300.0
```

For every sample and every parameter:

1. Draw `mean_e` from the `mean` spec — fixed (scalar) or `Uniform(min, max)`
   (dict). Same for `std_e`.
2. Integrate a critically-damped AR(2) anomaly `z(t)` (unit variance, smooth,
   correlation length `time_series.correlation_length`).
3. Return `x(t, e) = mean_e + std_e · z(t, e)`.

The script evaluates this on knots `time.seconds_per_knot` apart over
`[0, simulation_time]`, and the forward model interpolates between knots.
**Clipping:** AR(2) anomalies are unbounded, so a `{min, max}` `mean` spec also
clips the trajectory to that range (no solver-unsafe values); an explicit
`clip: {min?, max?}` block next to `mean`/`std` takes precedence.

### 5. Adding a sampler

A new sampler implements `sample_prior(time_coords, rng_key) ->
xarray.Dataset` with `(time, ensemble)` arrays per parameter (time-independent
ones as `(ensemble,)`) and accepts `ensemble_size`; put it in
`src/pyurbanair/training_data/` and point the `_target_` of a `configs/params/`
file at it.

---

## Part B — Data loading

### 6. `TransitionDataset`

[libs/neural-surrogates/src/neural_surrogates/datasets/transition.py](../libs/neural-surrogates/src/neural_surrogates/datasets/transition.py)

A `torch.utils.data.Dataset` that flattens every trajectory in a split
into `K`-step training samples (`K = pushforward_steps`, default `1`).
Each sample anchors at trajectory time `t`, returns `state_n` at `t` and
`state_next` at `t+K`, and provides the `K` parameter vectors needed to
unroll the model forward. A split with `N` trajectories of length `T`
produces `N · (T − K)` samples; shuffling a `DataLoader` over it samples
uniformly across all transition windows and all trajectories. With `K=1`
this reduces to one-step transition pairs (the original behavior); see
§10 for how the trainer uses `K>1`. `num_history_steps` (`H`, default `1`)
is the mirror-image *backward* window — see below. Each item is a dict:

| Key          | Shape       | Notes |
|---|---|---|
| `state_n`    | `(H·C, *grid)` | velocity channels stacked in `state_vars` order, for the history window `t−H+1 … t` flattened onto the channel axis **oldest first** (`H = num_history_steps`, default `1` → the plain `(C, *grid)` snapshot at `t`) |
| `state_next` | `(C, *grid)` | snapshot at time `t + K` — the pushforward target |
| `params_n`   | `(K, P)`    | inflow params at steps `t, …, t+K-1`; scalar params (e.g. uDALES `pressure_gradient_magnitude`) are broadcast along `time` |
| `geometry`   | `(*grid,)`  | binary mask: `1` = fluid, `0` = obstacle. The item's *trajectory's* mask; equal masks are content-deduped to one shared tensor at init |
| `geom_features` | `(C, *grid)` | SDF / ∇SDF channels — present **only** when built with a non-`none` `sdf_features` mode (default `none`); `C` = 1 (`sdf`), 3 (`grad`) or 4 (`both`); one tensor per unique mask |

`RolloutTransitionDataset` (same module) is a `TransitionDataset` whose items
also carry `state_targets` `(K, C, *grid)`: every intermediate snapshot
`t+1 … t+K` (`state_next` is the last of them), collated to
`(B, K, C, *grid)`. It reads the `H + K` contiguous frames `t−H+1 … t+K`
in one read (against `H + 1`), so `K + H` frames per sample leave disk. It
serves `Trainer`'s `rollout_loss: sum` (§10) and the SSRollingUrbanNet
baseline.

The geometry mask is read from each state file's `geometry_var`
(default `"blanking"`, the obstacle mask every generated corpus carries
(§1), inverted to the `1`-is-fluid convention). For data without one,
the fallback marks fluid cells as those with a non-zero stacked state in
that trajectory's first snapshot; ground-and-building cells stay 0.

#### State history (`num_history_steps`)

`num_history_steps` (`H`, default `1`) is the **backward** window — the
mirror image of `pushforward_steps` (`K`, the forward horizon). With
`H>1` each sample carries the `H` consecutive snapshots `t−H+1 … t`
instead of the single snapshot at `t`; `state_next`, `params_n`,
`geometry` and `geom_features` are unchanged.

The window is **pre-flattened onto the channel axis, oldest first**, so
`state_n` is `(H·C, *grid)` with channel order `[u,v,w @ t−H+1, …, u,v,w
@ t]` — the newest frame is always the last `C` channels, `state_n[-C:]`.
That one convention is what the architectures take as their residual base
(§7), what the trainer's ring buffer appends to (§10) and what the
forward model's rollout buffer holds (§12); nothing downstream ever sees
a time axis. `transition_collate` is shape-agnostic and stacks it to
`(B, H·C, *grid)`.

Anchors start at `t = H−1` so every sample has a full window: a
trajectory of length `T` contributes `T − K − (H−1)` samples (the window
trims the front, the horizon still trims the back) and needs at least
`K + H` snapshots — a shorter one raises a `ValueError` naming both
knobs. `set_pushforward_steps` rebuilds the index with the same offset,
so `H` survives the pushforward curriculum (§10).

`H=1` reproduces the historyless item byte for byte (same keys, same
tensors, same `len()`), so existing configs and checkpoints are
unaffected. `PatchTransitionDataset` accepts the key but raises
`NotImplementedError` for `H>1` — its per-patch item schema and the
domain-decomposed model both assume one `C`-channel block (§14) — and
`SnapshotDataset` is unaffected.

#### Multi-geometry splits (`TrajectoryBatchSampler`)

Random-geometry training data (§3) gives every trajectory its own grid
and geometry. The dataset handles this natively: geometry, SDF features
and state shapes are all per-trajectory, with equal masks deduped to one
tensor object — a single-geometry split therefore behaves byte-identically
to the fixed-domain dataset (one mask in memory, plain shuffled batching
works unchanged). What plain shuffling *cannot* do on a multi-geometry
split is stack different grids into one batch, so
[`TrajectoryBatchSampler`](../libs/neural-surrogates/src/neural_surrogates/datasets/sampler.py)
draws every batch from a single trajectory: `default_collate` sees one
shape and `transition_collate` ships that trajectory's mask (it fails
loud on a mixed-geometry batch rather than training against the wrong
mask). Batches are shuffled across trajectories each epoch, and the
per-trajectory batch size is `min(batch_size, max(1, cell_budget // cells))` —
the `cell_budget` (total grid cells per batch) keeps memory flat across
domain sizes (the UrbanTALES realistic pool spans ~25× in cell count).
The sampler re-reads the dataset's flat index at each epoch, so the
pushforward curriculum (`set_pushforward_steps`) propagates without a
rebuild. [training.yaml](../configs/surrogate/training.yaml) ships it in
the `batch_sampler:` block (`batch_sampler: null` falls back to the plain
shuffled DataLoader); the trainer keys its device-side geometry/SDF cache on the batch's mask,
so `state_mean`/`std` stats, the masked loss and the SDF features always
match the current batch's trajectory. The P3D wrapper itself accepts any
grid divisible by 16 (§7), which the random-geometry generator
guarantees. With `torch.compile` P3D requires `dynamic=False`, i.e. one
recompile per distinct grid shape — fine for the idealized pool (14
shapes at 2 m resolution), impractical for the realistic pool (~98
shapes); leave `compile_model: false` there.

`group_by` (default `trajectory`, the behaviour above, with the same batches
for a seed as before the key existed) can be set to `grid`: batches then hold
frames of *any* trajectories on one grid shape — shuffled within each shape,
batch order shuffled across shapes, `shuffle: false` a fixed shape-major order
— so a step sees several geometries instead of one trajectory's correlated
frames. `batch_size`, `cell_budget` and `drop_last` apply per shape (`len()`
and `batch_sizes` follow). The geometry then varies within a batch, so only
the snapshot collates (`snapshot_collate` / `snapshot_history_collate`, which
fall back to stacking per-sample masks and SDF features as `(B, *grid)` when
the items' deduped masks are not one object) and the latent-cache items (whose
`geom` the default collate stacks) support it; `transition_collate` rejects
the mixed batch. `_prepare_snapshot_batch` uploads such per-sample geometry
directly and never caches it, so its shared-geometry cache cannot go stale.
Each sample of a mixed batch may reopen its trajectory's file in the worker
(one file is kept open), which a latent cache's memory maps make cheap.

#### SDF geometry features (`sdf_features`)

Built with a non-`none` `sdf_features` mode (default `none`), the dataset also
ships a geometry-feature tensor `geom_features` alongside the mask, drawn from the
clamped signed distance field `sdf_n` and its unit gradient `(g_z, g_y, g_x)`, all
bounded in `[-1, 1]` and in **cell** units (see
[`neural_surrogates.sdf.sdf_features`](../libs/neural-surrogates/src/neural_surrogates/sdf.py)).
The `sdf_features` mode selects which channels: `sdf` (the SDF only, `C=1`), `grad`
(the gradient only, `C=3`) or `both` (`C=4`); `true`/`false` are accepted as
aliases for `both`/`none`, so already-trained configs load unchanged. The
sub-modes are exact slices of the full 4-channel stack — the full stack is always
computed (the gradient needs the unclamped SDF) and then sliced, so a mode can
never diverge from the full computation.
`sdf = EDT(mask) − EDT(1 − mask)` is positive in fluid, negative in solid; the
gradient (from the *unclamped* SDF, normalised) points away from the nearest
wall. The single EDT is computed **once at init** from the (shared) mask — never
per `__getitem__` and never inside the training step — and `transition_collate`
ships it once per batch as `(1, C, *grid)`, exactly like the mask. `sdf_clamp_cells`
(default `32`) is the clamp radius `L`: `sdf_n = clip(sdf, −L, L) / L`. The
features enter the model stem **raw** (no z-scoring, no masking) and are excluded
from `_compute_normalization_stats`. Only `P3D` consumes them today (§10, §7);
see the SDF plan in [archive/sdf_features_plan.md](archive/sdf_features_plan.md).

#### Memory model

`__init__` only walks each state file to read `ds.sizes["time"]` (metadata
only) so it can build the flat `(traj, t)` index. Parameters and the
static geometry mask are loaded eagerly (both are small). The unique masks
and their SDF features are then copied into one shared-memory buffer each
(`share_once`, also used by `SnapshotDataset`): a loader worker otherwise
moves every tensor it ships into shared memory first, so each worker would end
up holding its own copy of every geometry it served (on the realistic corpus
~12 GB per worker, ~180 GB for 15 workers). State
snapshots are read lazily on each `__getitem__` via a single
`xr.open_dataset(..., cache=cache).isel(...)` covering that sample's own
slices (`[t, t+K]`, or the `H` history frames plus `t+K`) — only those
ever leave disk per sample, regardless of `K`. The
intermediate ground-truth states are never read because the pushforward
unroll feeds the model its own predictions in their place.

The `cache` constructor flag (`cache: bool = False`) is threaded straight
into xarray:

- `cache=False` (default) — every `.values` read goes to disk; only the
  current sample's own slices are materialized; nothing accumulates.
  Use this for large datasets that don't fit in RAM.
- `cache=True` — xarray keeps every read slice in memory, so after one
  epoch all visited trajectories are resident and subsequent epochs are
  disk-free. Use this when the dataset comfortably fits in RAM and you
  want maximum iteration throughput.

State file handles are kept in a per-process `_state_cache` dict; a
`__getstate__` hook drops the cache before pickling so each `DataLoader`
worker rebuilds its own handles (avoids sharing netCDF descriptors across
processes).

---

## Part C — Architectures and training

### 7. Components

| Piece | File |
|---|---|
| `SimpleConv` baseline | [libs/neural-surrogates/src/neural_surrogates/architectures/simple_conv.py](../libs/neural-surrogates/src/neural_surrogates/architectures/simple_conv.py) |
| `UNetConvNeXt` architecture | [libs/neural-surrogates/src/neural_surrogates/architectures/unet_convnext.py](../libs/neural-surrogates/src/neural_surrogates/architectures/unet_convnext.py) |
| `UPT` architecture | [libs/neural-surrogates/src/neural_surrogates/architectures/upt.py](../libs/neural-surrogates/src/neural_surrogates/architectures/upt.py) |
| `P3D` architecture | [libs/neural-surrogates/src/neural_surrogates/architectures/p3d.py](../libs/neural-surrogates/src/neural_surrogates/architectures/p3d.py) |
| `BaseTraining` (shared machinery) | [libs/neural-surrogates/src/neural_surrogates/training/base.py](../libs/neural-surrogates/src/neural_surrogates/training/base.py) |
| `Trainer` (full-grid train/val loop) | [libs/neural-surrogates/src/neural_surrogates/training/standard.py](../libs/neural-surrogates/src/neural_surrogates/training/standard.py) |
| `TransitionDataset` | [libs/neural-surrogates/src/neural_surrogates/datasets/transition.py](../libs/neural-surrogates/src/neural_surrogates/datasets/transition.py) |
| Run script | [scripts/surrogate/train.py](../scripts/surrogate/train.py) (`task: stepper`, built in [tasks.py](../scripts/utils/tasks.py)) |
| Config | [configs/surrogate/train_stepper.yaml](../configs/surrogate/train_stepper.yaml) + [training.yaml](../configs/surrogate/training.yaml) |

All architectures share the contract
`forward(state, params, geometry) -> state_next`. The geometry mask is
concatenated to the state along the channel dimension at the stem; how
parameters enter depends on the architecture.

**State history (`num_history_steps`).** Every next-step architecture —
`SimpleConv`, `UNetConvNeXt`, `P3D`, `UPT` — takes `num_history_steps`
(`H`, default `1`) as a trailing keyword argument and exposes
`self.num_history_steps` and `self.n_input_state_channels = H ·
n_state_channels`. The `H` past frames arrive **pre-flattened onto the
channel axis, oldest first** (§6), so `state` is `(B, H·C, *grid)` and
the newest frame is `state[:, -C:]`; the architectures never see a time
axis. Only the **input** widens — `SimpleConv.conv` / `UNetConvNeXt.stem`
/ P3D's `in_channels` / UPT's `feat_dim` count `H·C` state channels —
while the output head still emits `n_state_channels`. The z-score buffers
`state_mean` / `state_std` also stay length `C`, so `set_normalization`
and existing checkpoints are untouched and `_normalization_signature`
needs no history key; each architecture tiles them `H`× at its one input
use site. Residual-predicting models add the **newest** frame
(`state[:, -C:] + out`), and the geometry mask broadcasts over the whole
`H·C` input. `H=1` gives an identical state dict and a bit-identical
forward output versus a model built without the argument. The dataset and
the model must agree: `train.py` stamps the dataset's `num_history_steps`
onto the architecture (§10). `DomainDecomposed` (§14) and `TadpoleTimeStepper` (§31)
accept the key but raise `NotImplementedError` for `H>1`.

**SDF geometry features (P3D).** `P3D` accepts an optional `sdf_features` mode
(`none` | `sdf` | `grad` | `both`, default `none`) that widens the stem by the
selected channels, inserted right after the mask: stem order `[state, geometry,
<sdf channels>, params, extra]` where `<sdf channels>` is `sdf_n` (`sdf`), `g_z,
g_y, g_x` (`grad`), or all four (`both`). It advertises `n_geom_feature_channels`
= 1 / 3 / 4 accordingly (`true`/`false` alias `both`/`none`). The dataset and the
model must agree on the mode: `train.py` copies the architecture's mode onto the
dataset (§10).
During **training** the features arrive precomputed via a `geom_features=`
argument (shipped by `TransitionDataset`/`transition_collate` when
`dataset.sdf_features` is non-`none`; the trainer keys off `n_geom_feature_channels`
and fails loud if the batch lacks them). During **inference** callers keep the
`(state, params, geometry)` contract unchanged — the model self-computes the
features from the mask and caches them on the geometry tensor's identity, so the
EDT runs once per rollout (step 1) and every later step hits the cache. The
default (`none`) keeps `in_channels` and the whole state dict byte-identical, so
existing checkpoints load untouched. The EDT is **never** run inside the training
step or a `torch.compile`'d region. Other architectures can adopt the same
`n_geom_feature_channels` + `geom_features=` convention later.
The autoregressive driver (`NeuralSurrogateForwardModel._rollout_chunk`) also
computes `geom_features` **once per rollout** and passes it into every internal
step for models that advertise `n_geom_feature_channels > 0` **and** expose the
`_sdf_features` hook (the Tadpole field-IO mixin), so an SDF-enabled stepper that
lacks its own identity cache (e.g. the Tadpole time-stepper) runs the EDT only
once rather than per step. Every other model keeps the byte-identical
`(state, params, geometry)` call: P3D with SDF features self-computes and caches
on the geometry tensor's identity internally (as above), and `none` / UPT expose
no feature channels.

### 8. `SimpleConv` — baseline

Single `Conv3d` layer over `(state ⊕ geometry)` along the channel dim.

- **Input channels**: `n_state_channels + 1` — the state channels stacked
  in `state_vars` order, with the binary geometry mask appended
  (`num_history_steps · n_state_channels + 1` under a history window, §7).
- **Output channels**: `n_state_channels` — one channel per state var.
- **Parameter injection**: each inflow parameter is broadcast-added to a
  distinct output channel (param `i` → channel `i`). If
  `n_params < n_state_channels` the extra channels receive zero bias. If
  `n_params > n_state_channels` construction raises.

The model predicts `state_next` directly; there is no residual /
delta-state structure.

### 9. `UNetConvNeXt` — 3D UNet with ConvNeXt blocks

#### `_ConvNeXtBlock3d`

- **Depthwise conv** `Conv3d(C, C, k, groups=C)` — large-kernel spatial
  mixing per channel.
- **GroupNorm(1, C)** — channel-wise normalization (LayerNorm-equivalent
  for conv tensors).
- **Pointwise expand** `Conv3d(C → C·expansion, 1)` → **GELU** →
  **Pointwise project** `Conv3d(C·expansion → C, 1)` — the inverted
  bottleneck MLP.
- **Parameter bias injection**: a `Linear(n_params, C)` projects the
  per-sample inflow vector to one bias per channel; that bias is
  broadcast-added over all spatial positions inside *every* block, so
  params modulate every layer of the network.
- Residual connection wraps the whole block.

#### `UNetConvNeXt`

- **Stem**: `Conv3d(n_state_channels + 1, base_channels, 3)` — widened to
  `num_history_steps · n_state_channels + 1 + extra_in_channels` when
  either knob is set (§7, §14).
- **Encoder**: for each level `i`, a stage of `depths[i]` ConvNeXt
  blocks at `base_channels · channel_mults[i]`, then a stride-2 `Conv3d`
  to the next stage's channel count. Each pre-downsample activation is
  stashed as a skip.
- **Bottleneck**: one stage at the deepest channel count.
- **Decoder** (mirror): `ConvTranspose3d` upsamples, a 1×1 `Conv3d`
  fuses the upsampled tensor concatenated with its skip, then another
  stage of ConvNeXt blocks.
- **Head**: `Conv3d(base_channels, n_state_channels, 1)` — predicts
  `state_next` directly (no residual / delta-state structure yet).
- **Arbitrary input shapes**: `_pad_to_multiple` pads `(D, H, W)` up to
  a multiple of `2^n_levels` before the stem, then the head output is
  cropped back to the original spatial shape. Lets odd grid sizes
  (e.g. `5×7×11`) round-trip cleanly.

#### Size presets

[architectures.yaml](../configs/surrogate/architectures.yaml) holds
`unet_convnext_{tiny,small,medium,large,xlarge}` (all with
`separable_dwconv`, `normalize`, `residual`, FiLM conditioning):

| Preset | base | mults | depths | kernel | expansion |
|---|---|---|---|---|---|
| tiny | 8 | [1, 2] | [1, 1] | 3 | 2 |
| small | 16 | [1, 2, 4] | [1, 1, 1] | 5 | 4 |
| medium | 32 | [1, 2, 4, 8] | [3, 3, 3, 3] | 7 | 2 |
| large | 32 | [1, 2, 4, 8] | [2, 2, 2, 2] | 7 | 4 |
| xlarge | 48 | [1, 2, 4, 8] | [3, 3, 3, 3] | 7 | 4 |

The same file holds `p3d_{tiny,small,medium,large,xlarge}` (`P3D` sizes S/B/L;
`p3d_medium`, the `train_stepper` default, adds `sdf_features: both`).

### 9a. `UPT` — Universal Physics Transformer

[libs/neural-surrogates/src/neural_surrogates/architectures/upt.py](../libs/neural-surrogates/src/neural_surrogates/architectures/upt.py)

UPT treats the fluid cells as an **unstructured point cloud** and avoids
all convolutions on the full grid. One forward step:

1. **Gather fluid points.** The geometry mask is used to extract fluid
   cell indices and their `(z, y, x)` integer coordinates — obstacle
   cells stay zero throughout and are never fed to the network.
2. **Encode onto supernodes.** `EncoderSupernodes` builds a sparse
   neighbourhood graph (radius `r`, up to `max_degree` neighbours per
   supernode) and pools the `num_supernodes` supernode features via a
   GNN message MLP (`gnn_dim`) into `enc_depth` transformer layers,
   then projects to `num_latent_tokens` latent tokens via a perceiver
   cross-attention tail.
3. **Approximate in latent space.** `Approximator` runs `approx_depth`
   self-attention layers over the latent tokens.
4. **Decode back to fluid cells.** `DecoderPerceiver` uses cross-attention
   from the latent tokens to the query fluid-cell positions, producing
   `n_state_channels` values per fluid cell.
5. **Scatter to grid.** Decoded values are written back at the fluid
   indices; obstacle cells stay 0.

**`_geom_cache`.** The supernode selection, neighbour graph, and fluid
indices are a pure function of the geometry. They are cached in
`self._geom_cache` keyed on `(total_cells, n_fluid, device, dtype)`, so
the expensive `cdist`-based neighbour build runs only on the first step
for a given geometry and is reused every subsequent step.

**Key knobs:**

| Knob | Default | Notes |
|---|---|---|
| `normalize` | `True` | Z-score state channels and inflow params before the encoder, de-normalise the output. **Load-bearing**: raw `inflow_angle` (~50°) swamps the velocity channels (~1 m/s); without normalisation the encoder's input projection ignores the state and the rollout collapses. |
| `predict_residual` | `True` | Predict the *change* `state_{t+1} − state_t` rather than the absolute next state. At the compression ratios affordable on dense ~256k-cell grids, an absolute prediction collapses to a smooth mean; the residual keeps the task well-scaled and makes near-identity the model's natural default. |
| `cond_dim` | `None` | `None`: inflow params are concatenated to every fluid-cell's feature vector. If set, params are projected to a `(B, cond_dim)` DiT condition vector passed to all transformer stacks. |
| `attention_type` | `"dot_product"` | Self-attention implementation for all transformer stacks (perceiver cross-attention tails are unaffected). Options: `"dot_product"` (standard scaled-dot-product), `"dot_product_slow"`, `"efficient"` (linear), `"linformer"`, `"transsolver"`. `"transsolver"` requires `attention_kwargs: {num_slices: N}`. |
| `extra_in_channels` | `0` | Extra input-only channels gathered at fluid cells raw (no normalisation) and concatenated before the params. Used by the DD wrapper to feed per-patch coarse context + positional encodings. Default 0 keeps the state dict byte-identical to a model built without the argument. |

**Normalization stats.** Computed by `get_normalization_stats`
([training/data_utils.py](../libs/neural-surrogates/src/neural_surrogates/training/data_utils.py)):
streamed file-by-file over the training split in
float64, restricted to fluid cells via each trajectory's geometry mask
(per-trajectory on multi-geometry splits). Installed via
`model.set_normalization(state_mean, state_std, param_mean, param_std)`;
stored as buffers `state_mean/state_std/param_mean/param_std` and saved
with the checkpoint so rollout/test callers get the correct
standardisation for free.

The streaming pass is slow on large splits, so it is **cached in the data
folder** at `<root_dir>/normalization_stats/<split>.npz`. The cache is keyed by a signature of every
input the computation reads — dataset class, split name, `state_vars`/`param_names`
order, `geometry_var`, and each state file's `(name, size, mtime)` — so
regenerating or editing the training data (or changing any of those
knobs) invalidates it and forces a recompute; `pushforward_steps` is not
part of the key (the stats span every snapshot regardless of horizon). A
missing/corrupt/stale cache silently recomputes, and a write failure is
non-fatal. This is purely a training-time speedup — inference still reads
the stats from the checkpoint buffers, not this file.

**Shared-geometry fast path.** Within one forward call, all batch members
voxelise the same STL onto the same grid, so one point set and supernode
graph serves the whole batch. The shared-geometry guard checks that all
batch members have the same number of fluid cells (`O(B)` reductions per
step, not `O(B·N)`) and falls back to a per-sample loop only when they
differ.

#### Size presets

[architectures.yaml](../configs/surrogate/architectures.yaml) holds
`upt_{tiny,small,medium,large,xlarge}` with `attention_type: dot_product`;
`normalize`, `predict_residual` and `cond_dim` keep their class defaults.

### 10. `Trainer` / `BaseTraining` and run script

`Trainer`
([training/standard.py](../libs/neural-surrogates/src/neural_surrogates/training/standard.py))
is a thin subclass of `BaseTraining`
([training/base.py](../libs/neural-surrogates/src/neural_surrogates/training/base.py)).
`BaseTraining` holds all architecture-agnostic machinery; `Trainer`'s
additions are `_final_loss` — a masked element-wise `loss_fn(pred,
target)` applied to the final rollout step — and the `rollout_loss` option
(below), which can supervise every rollout step instead. `PatchTrainer` overrides the
same hook with the four-term Eq (9) loss instead (see §18).

`BaseTraining.__init__` accepts `model`, `train_loader`, `val_loader`,
`optimizer`, `loss_fn`, `num_epochs`, `device`, plus a rich knob set:

| Knob | Purpose |
|---|---|
| `patience` | epochs without val improvement before stopping (default `None`, disabled) |
| `weights_path` | path for best-val `weights.pt` (written on every improvement, reloaded at end) |
| `amp` / `amp_dtype` | mixed-precision autocast (`bfloat16` by default) with grad scaling |
| `compile_model` / `compile_dynamic` | `torch.compile` the model before training |
| `compile_modules` | regional compile: `nn.Module.compile` every submodule whose path (without peft's `base_model.model.` prefix) matches one of these globs, in place, so state-dict keys and LoRA merging are unchanged; dynamic shapes unless `compile_dynamic` says otherwise. For the DFT's conv blocks: `[dft.encoder.conv_encoder.conv_encoder.blocks.*, dft.decoder.conv_decoder.conv_decoder.blocks.*]` (untested on GPU) |
| `activation_checkpoint_modules` | activation checkpointing: every submodule whose path (matched like `compile_modules`) matches one of these globs keeps only its inputs for backward and recomputes its forward there (`torch.utils.checkpoint`, non-reentrant, so frozen layers' LoRA adapters still get gradients; the autocast state is replayed). Same loss and gradients (bit-identical on CPU; on the GPU within rounding, as cuDNN may pick other kernels for the recompute); only the instance `forward` is replaced, so state-dict keys and LoRA merging are unchanged. Calls under `no_grad` (the pushforward prefix, validation) run plain. For the DFT, `[dft.encoder.conv_encoder, dft.encoder.transformer_encoder, dft.decoder.transformer_decoder, dft.decoder.conv_decoder]` cuts the peak memory of a 2-grad-step sample by ~60 % at ~+30–50 % step time, the conv blocks alone (`dft.encoder.conv_encoder.conv_encoder.blocks.*`, `dft.decoder.conv_decoder.conv_decoder.blocks.*`) by ~27–43 % at ~+6–11 % (see [dft_training_speed_handover.md](plans/dft_training_speed_handover.md) for the measured cost). Default `null` (off) |
| `unroll_no_grad_modules` | **approximate gradient**, default `null` (off): the matched submodules (globs as above) run under `no_grad` in every gradient-carrying rollout step except the last (`grad_unroll_steps` ≥ 2), so their parameters keep only the last step's gradient term while every other gradient is unchanged; a no-op at horizon 1. For the DFT, `[dft.encoder]` drops the encoder-LoRA term of the first of the two gradient steps (measured cost and gradient change in [dft_training_speed_handover.md](plans/dft_training_speed_handover.md)) |
| `channels_last` | `channels_last_3d` memory layout for faster 3D-conv kernels |
| `cudnn_benchmark` / `tf32` | CUDA backend tuning (autotuned conv, Ampere TF32). The autotune runs once per new (grid, micro-batch) shape, ~100 conv configurations per grid for the DFT, and is CPU-bound cuDNN plan building while the GPU idles: ~12 s per new grid on an RTX 3090 with the S autoencoder (vs ~0.8 s with it off; `torch.backends.cudnn.benchmark_limit` does not shorten it), ~25 min per job for the 69 realistic grids on the H100. Off, steady-state steps were 4-7% slower, so keep it on for long runs and turn it off for runs shorter than ~8 h (smoke tests) |
| `pushforward_epochs_per_step` / `pushforward_start_steps` | pushforward-horizon curriculum (see below) |
| `rollout_loss` | `Trainer` only: `final` (default) supervises the last rollout step only; `sum` every step, needs a `RolloutTransitionDataset` (see **Rollout loss** below) |
| `lr_warmup_epochs` / `lr_warmup_start` / `lr_min` / `lr_warmup_per_step` | linear warmup → cosine annealing LR schedule; the warmup steps per epoch, or per optimizer step with `lr_warmup_per_step` (default `false`) |
| `grad_clip_norm` | gradient clipping (`torch.nn.utils.clip_grad_norm_`) |
| `grad_accum_steps` | micro-batches summed into one optimizer step (default 1); each loss is divided by its group's size, so a step sees the group's mean. The LR schedule steps per epoch, and a per-step warmup counts optimizer steps (`_optimizer_steps_per_epoch()`: `ceil(batches / grad_accum_steps)`, or the batch sizes the sampler draws in that epoch's shuffle, grouped as with `grad_accum_samples`). Not with the AE's discriminator |
| `profile_steps` | `[start, count]`: run micro-batches `start .. start+count-1` (0-based) of epoch 0 under `torch.profiler` (CPU + CUDA, no shapes/stacks) and write `profile.txt` next to `weights.pt`: wall time, it/s and kernel-busy fraction of the window, then the top 40 ops by self device time (self CPU time on CPU). Place it after the cuDNN-benchmark warm-up. Default `null` (off, no syncs); a resumed run does not profile; a window past the epoch end closes there |
| `grad_accum_samples` | instead of `grad_accum_steps` (setting both raises): sum micro-batches until at least N samples, then step on the per-sample mean (each batch's loss weighted by its size, the grads divided by the group's sample total). A fixed effective batch when `cell_budget` varies the micro-batch size; a group overshoots N by less than one micro-batch, and the epoch's last group is flushed short. `null` (default) is off. Not with the AE's discriminator |
| `checkpoint_every` / `resume` | full checkpoint (model + optimizer + scheduler + scaler + curriculum) for resume |

`fit()` runs the loop; each epoch calls `_train_epoch` then `_validate`
and prints the mean losses. Batch unpacking assumes the `TransitionDataset`
dict layout (`state_n`, `state_next`, `params_n`, `geometry`).

**Pushforward trick.** When the dataset is built with
`pushforward_steps=K>1` ([Brandstetter et al., 2022](https://iclr-blogposts.github.io/2023/blog/2023/autoregressive-neural-pde-solver/)),
`params_n` arrives as `(B, K, P)` and the rollout runs the model through
`K-1` steps under `torch.no_grad()` starting at `state_n`, then takes one
gradient-tracked step against `state_next` (the snapshot at `t+K`). This
exposes the network to its own predictions during training — closing the
distribution gap that pure one-step training leaves — without
backpropagating through the unroll. With `K=1` (the default) the inner
loop is skipped and behaviour is identical to one-step training.
Validation uses the same rollout, so with `K>1` the checkpointed best-val
model minimises a `K`-step error rather than a one-step error.

**Rollout loss (`rollout_loss`).** With `final` the network is only ever
supervised `K` steps ahead of a true state, so it learns the conditional
mean `K` steps ahead, which is smooth (small scales damped after one step).
`rollout_loss: sum` supervises every step `i = 1 … K` against its own
target (`state_targets`) and trains on the **mean** of the `K` masked
per-step losses (a mean, not a sum, so the loss scale and the learning
rate match `final`'s; the logged `train_loss` is that mean). Gradients:
the last `g = grad_unroll_steps` steps backpropagate through their chain
as with `final` (each of their losses through the chain steps before it);
each of the first `K − g` steps gets the gradient of its own one-step
loss from its detached input (truncated, as pushforward), so step 1 is
trained from the true state; every prediction is fed on detached outside
the chain. During training each early step's loss is backpropagated at
once (`BaseTraining._backward_part`, which applies the micro-batch's
accumulation weight and grad scaling), so its graph is freed before the
next step: the peak memory stays that of the `g`-step chain, as with
`final`. The compute does not: every step is a forward + backward instead
of `K − g` `no_grad` forwards, about `3K / (K − g + 3g)` times the model
work (1.67× at `K = 5`, `g = 2`, with a backward ≈ 2 forwards), plus the
`K + H` frames read per sample. Each early step has its own autocast
context, left before its backward; no step runs under `no_grad`, so the
cast cache cannot be poisoned. `unroll_no_grad_modules` still applies to
the chain steps but the last. Validation always uses `final` at the
dataset's horizon, so `val_loss` stays comparable between the two
settings. The per-step losses are logged as `train_step_<i>` in
`metrics.csv` and on the epoch line. `sum` with a batch without
`state_targets` raises. Tests:
[test_rollout_loss.py](../tests/neural_surrogates/test_rollout_loss.py).

In practice (size B on `pyudales_realistic`,
[dft_rollout_sum_loss.md](plans/implemented/dft_rollout_sum_loss.md)): `sum`
trained from scratch (horizon ramped 1 → 3, `grad_unroll_steps` = 3) closes
the DFT's small-scale deficit at canopy top (−0.4 dB at 4–8 cells against
`dft_b`'s −6 to −7.6 dB); a few epochs of `sum` on top of a `final`-trained
model recover only ~2 dB. Such a model keeps its own fluctuations, so it
needs the inlet forcing replaced rather than added at inference (§11).
The horizon-3 `val_loss` does not rank long rollouts: judge runs with
`workflows/compare_surrogates.sh`.

**Pushforward curriculum.** Setting `pushforward_epochs_per_step` enables a
curriculum that starts the rollout horizon at `pushforward_start_steps`
and increments it by one every `pushforward_epochs_per_step` epochs up to
the dataset's `pushforward_steps`. This lets the model first learn one-step
transitions before being exposed to its own compounding errors.

**State history.** `BaseTraining` reads the backward window off the eager
model (`num_history_steps` and `n_state_channels`, both `getattr`-defaulted
so a pre-history architecture stays on the one-step path). There is no new
trainer config key — the window is a property of the architecture. The
pushforward rollout then *rolls* its input instead of replacing it:
`_advance_history(state, pred)` returns `pred` itself at `H=1`
(byte-identical to the old `state = self._model_forward(...)`) and otherwise
`cat([state[:, C:], pred], dim=1)` — drop the oldest frame, append the
prediction, so the newest frame stays last. It is called at both rollout
sites (the `no_grad` prefix steps and the gradient-bearing ones). Nothing
else moves: `state_n` is still 5-D, so the `channels_last_3d` cast and the
geometry `expand` are unaffected, and both `_final_loss` hooks compare a
`(B, C, *grid)` prediction against `state_next` regardless of `H`.
`PatchTrainer` only ever sees `H=1` (§14).

**LR schedule.** When `lr_warmup_epochs` is set the optimizer's LR ramps
linearly from `lr_warmup_start` to its configured peak over the warmup
window, then cosine-anneals down to `lr_min` over the remaining epochs.
`lr_warmup_epochs=None` (default) keeps the LR fixed. The LR changes once per
epoch, so epoch 0 runs entirely at `lr_warmup_start`. With
`lr_warmup_per_step=true` the warmup instead advances after every optimizer
step: the first step uses `lr_warmup_start` and the peak is reached at the
start of epoch `lr_warmup_epochs`, after which the cosine steps per epoch as
before (`trainer.lr_warmup_epochs=1 trainer.lr_warmup_per_step=true` warms up
over the first epoch only). The scheduler decides from its own step count
whether it is still warming up, so a resumed run continues where it stopped.
The warmup's step count is taken per epoch, in that epoch's shuffle and at its
curriculum horizon (a shorter rollout leaves more samples per trajectory), so the ramp ends with
the last step of epoch `lr_warmup_epochs - 1`.
The logged `lr` is the LR at the start of each epoch. `fit()` also calls the
batch sampler's `set_epoch(epoch)` (`TrajectoryBatchSampler` seeds its
shuffle with `seed + epoch`), so a resumed run draws the batches the
uninterrupted run would have, not the shuffles of its first epochs again.

**Best-checkpoint saving.** When `weights_path` is set, the trainer
writes `model.state_dict()` to that path every time the val loss
improves, and reloads it into the model at the end of `fit()` so the
returned model is the best-val checkpoint (not the last epoch). `train.py`
passes `weights_path=<weights_dir>/<name>/weights.pt`, so nothing needs to
be saved by the caller after `fit()`.

Every best-weight save also writes `best_val.json`. On resume this score takes
precedence over a worse score in an older periodic checkpoint, for both plain
training and merged LoRA exports. Plain checkpoints predating the sidecar are
handled by evaluating the saved best weights once, then restoring the resumable
checkpoint model and torch RNG before continuing. Optional `checkpoint_metadata`
lets a training script attach a semantic contract to the checkpoint; a supplied
contract must match saved metadata before any model/optimizer state is loaded.
Increasing `num_epochs` on resume extends the cosine horizon while preserving
the checkpoint's current learning rate. It continues decreasing to `lr_min`;
a run already at `lr_min` stays there instead of cycling back upward.

**Early stopping.** `patience` (class default `None`, disabled; `20` in
`training.yaml`) halts training after that many epochs without val-loss
improvement.

The model and dataloaders are deliberately **constructed outside** the
trainer and passed in — this keeps `Trainer` agnostic to backend choice,
augmentation, and config structure.

### Run script and config

`train.py` with `task: stepper`
([train_stepper.yaml](../configs/surrogate/train_stepper.yaml)) does, via
`_stepper` in [tasks.py](../scripts/utils/tasks.py):

1. Copy `sdf_features` / `sdf_clamp_cells` from the architecture onto the
   dataset, so the dataset ships the geometry features the model takes.
2. `instantiate(cfg.dataset, split="train"|"val", dtype=...)` → two
   `TransitionDataset`s.
3. Stamp the dataset's `num_history_steps` and `param_vars` onto both
   `dataset:` and `architecture:` (the forward model (§12) rebuilds the net
   from `architecture` alone; the evaluation reads `dataset`), then
   `instantiate(cfg.architecture, n_state_channels=..., n_params=...)`.
   `init_weights` (a `weights.pt`) warm-starts it.
4. If the model has `set_normalization`, install the train-split stats from
   `get_normalization_stats` ([training/data_utils.py](../libs/neural-surrogates/src/neural_surrogates/training/data_utils.py),
   fluid cells only, float64, cached as in §9a).
5. Save the config to `<weights_dir>/<name>/config.yaml`, build the loaders
   (`build_loader`: the `TrajectoryBatchSampler` when `batch_sampler` is set,
   val unshuffled), and `instantiate(cfg.trainer, ..., optimizer=..., loss_fn=...,
   weights_path=<weights_dir>/<name>/weights.pt).fit()`. Rebuilding the
   architecture from `config.yaml` and loading `weights.pt` gives the trained
   model.

[training.yaml](../configs/surrogate/training.yaml) holds the shared
defaults (`trainer`, `loss: MSELoss`, `optimizer: AdamW`, `batch_sampler`,
`dataloader`, `dataset`, `paths.data_dir`); each training config overrides
what differs. The stepper architecture is picked from
[architectures.yaml](../configs/surrogate/architectures.yaml) (quote the
interpolation on the CLI):

```bash
pixi run -e dev python scripts/surrogate/train.py --config-name surrogate/train_stepper
pixi run -e dev python scripts/surrogate/train.py --config-name surrogate/train_stepper \
    'architecture=${architectures.unet_convnext_large}' name=unet_large \
    paths.data_dir=training_data/pylbm_barcelona \
    dataset.pushforward_steps=4 dataset.num_history_steps=3 \
    trainer.num_epochs=20 optimizer.lr=5e-4
```

[continue_dft.yaml](../configs/surrogate/continue_dft.yaml) continues a
trained DFT (default `dft_s`) on its own data, training the parameters its
`train_dft.yaml` run trained: the `finetune_stepper` task with fresh LoRA
adapters of the same preset and rank on its merged weights (zero at init, so
training starts from the pretrained model) plus the same
`trainable_modules`; the optimizer starts fresh. Keep its `lora` and
`trainable_modules` equal to the pretrained run's; optional runtime/memory
`architecture.*` overrides work as in §32b. It compiles the conv stems
(`trainer.compile_modules`) as the `dft_b` run did. With `dft_b`'s batch
settings (`cell_budget=7500000`) the summed loss ran out of memory on an
80 GB A100 with and without them (DelftBlue, torch 2.14; see
[dft_rollout_sum_loss.md](plans/implemented/dft_rollout_sum_loss.md)). It runs at the full
horizon from the first epoch with a one-epoch per-step warmup to a constant
`optimizer.lr` (`lr_min: ${optimizer.lr}`), on a `RolloutTransitionDataset`
so that `rollout_loss` `final` and `sum` runs read the same data:

```bash
pixi run -e cuda python scripts/surrogate/train.py --config-name surrogate/continue_dft \
    name=dft_s_sumloss trainer.rollout_loss=sum trainer.num_epochs=10
```

### 11. Evaluating steppers

[scripts/surrogate/evaluate_stepper.py](../scripts/surrogate/evaluate_stepper.py)
(block `stepper` of [eval.yaml](../configs/surrogate/eval.yaml)) rolls one or
several trained steppers out on the **same** test trajectories. Each model is
rebuilt from its `config.yaml` + `weights.pt` and its own training dataset
class on `split` (top-level `data_dir` puts every model on one dataset; `null`
uses each model's own). The dataset is built with `sdf_features=none`: an
SDF-consuming model computes its features from the mask at inference. A model
with `num_history_steps = H` is seeded with the true frames `0 … H-1` (the
first `H` frames of its prediction are the truth) and then steps with the
trajectory's own parameters up to `max_steps` frames (`null`: the whole
trajectory).

```bash
pixi run -e dev python scripts/surrogate/evaluate_stepper.py \
    'stepper.models=[model_weights/p3d_a,model_weights/p3d_b]' 'stepper.sample_indices=[0,1]'
```

Outputs in `stepper.output_dir`: `metrics.csv` (RMSE, MAE, relative L2,
final-step RMSE and rollout time per model and sample, plus their mean),
`rmse.png` / `rmse_mean.png` (RMSE per rollout step), `summary_metrics.png`,
`slices.png` (`|U|` truth / prediction / error), `tke_slices.png` (resolved
TKE, the per-cell time variance), `params.png` (the trajectory's parameters
with the inflow angle and speed recovered at the inlet) and `rollout.mp4`
(`animate: true`).

#### Inference-time inlet turbulence

A stepper's predictions are smooth at the inlet: the digital-filter turbulence
uDALES injects at the west face every `time_step` is lost. The top-level block
`inlet_turbulence` (in `eval.yaml` and in `comparison.yaml` for
`scripts/surrogate_comparison/run_models.py`, both off by default, but on in
`mode: replace` for DFT models through `model_defaults`, below) adds that
forcing back at inference only, without retraining:

```yaml
inlet_turbulence:
  enabled: false
  seed: null   # null: the truth run's own realization; int: a fresh one per trajectory
  apply: output  # input: u_t = F(u_{t-1} + forcing)
  mode: add      # replace: in place of the model's own fluctuations
  ramp_width: 4  # replace: columns over which the replaced share fades to 0
```

With `apply: input` (`evaluate_stepper.py` and `run_models.py`) the forcing is added only to
the frame fed back to the model, so the network advects it from the inlet and
the stored frames are its own outputs, without the thin forced band at the
west edge that `output` leaves.

`mode: replace` (either `apply`) swaps the forcing in for the prediction's own
fluctuations instead of adding it on top. Models that make their own
fluctuations end up with about twice the truth's turbulent energy when the
forcing is added (TKE ~1.6x with `output`, ~1.4x with `input`; ~0.45x with it
off), whereas uDALES prescribes the inflow rather than accumulating it. In
the cells the frame's new inflow reached (per frame and level, the first
`reach` columns of the strip) the result is the blend

    (1 - w(x)) * pred + w(x) * (mean_y(pred) + forcing)

with `mean_y` the prediction's mean over y per batch member, component, level
and column (the domain is y-periodic and the strip upstream of every
building). The model's y-mean is kept and the forcing put on top of it; the
forcing has its own nonzero y-mean, as uDALES injects it, so the strip's
y-mean is the model's plus the forcing's. `w = 1` up to the ramp, then falls
linearly by `1 / (B + 1)` per column to `1 / (B + 1)` in the last reached
column and 0 beyond it, so the strip joins the untouched model field without
a jump; in the ramp the forcing and the model's fluctuations are blended,
never stacked. `B = min(ramp_width, reach // 2)` per frame and level, so at
least half of every level's reach is fully replaced even near the ground,
where the inflow is slow and the reach short; `ramp_width: 0` is a hard edge.
The default 4 columns (16 m on the 4 m corpora, where U * dt / dx is about
6-12 columns) softens the edge while most of the strip is fully replaced.
Cells the frame's inflow did not reach keep the model's field (they carry
the earlier inflow, which the model advects), and solid levels (the ground)
are left as the model wrote them. `run_models.py` records `mode` and
`ramp_width` in `models.yaml` and as `inlet_turbulence_mode` /
`inlet_turbulence_ramp_width` attrs on the rollouts only in replace mode;
`evaluate_stepper.py` then adds an `inlet_turbulence_ramp_width` column to
`metrics.csv`. For `add` runs `models.yaml`, the rollout attrs and
`metrics.csv` are unchanged byte for byte (the saved `config.yaml` lists the
two new keys).

When enabled, one `neural_surrogates.inlet_turbulence.InletTurbulence` is built
per trajectory (`InletTurbulence.from_dataset(data, sample, seed)`) and called
on every predicted frame right after the model step, before the frame is stored
and fed back. It adds the fluctuations that entered through the inlet during
that frame's interval, laid out downstream by Taylor's hypothesis, to the
building-free columns upstream of the first building; obstacle cells are never
touched. The corpus must have been generated with inlet turbulence: the
generator settings are read from its `config.yaml`
(`model.forward_model.inlet_turbulence`, `nudging_config.profile_config`,
`experiment_name`, `training_data.output_frequency` or `time.output_frequency`)
and the spin-up from each state file's `spinup_time_s`; anything missing
raises. A fresh `seed` starts its stream at record 0. `run_models.py` keeps
the forcing out of `seconds_per_step` and records it in `models.yaml` and each
rollout's `inlet_turbulence_seed` attr (`truth` or the seed);
`evaluate_stepper.py`'s `rollout_seconds` includes it.

Known limitations: `seed: null` places frame `t` at solver time
`spinup + output_frequency * (t + 1)` on the truth's driver-record timeline.
Two corpus layouts:

- The archived generator's (`training_data.output_frequency` in config.yaml,
  as `pyudales_idealized`/`_realistic`): seeded by the config's
  `inlet_turbulence.seed` or the experiment name, every trajectory from driver
  record 0. That holds for test/val samples and single-sample train
  geometries; the second sample of a repeated train geometry continued the
  solver clock, so its forcing does not match its truth (it is still a valid
  realization).
- `scripts/surrogate/generate_data.py`'s (`time.output_frequency`): it seeds
  each sample (`data.seed * 100003 + member`, the member counting train, val,
  test in order) and runs the samples of a geometry back to back on one model,
  whose clock runs on, so a later sample's turbulence starts mid-history and a
  rerun after a crash restarts the clock. Each state file records both:
  `inlet_turbulence_seed` and `inlet_turbulence_start_record` (the global
  driver record the run started at). `seed: null` replays them and raises
  without them; a fresh `seed` needs neither. Corpora generated before these
  attrs existed (`pyudales_barcelona_finetune` and `_test`) had them written
  afterwards from their `hydra/generate_data/*/*/generate_data.log`
  (`global record N), ... seed=S`).

#### Inference-time y-periodicity

uDALES domains are periodic in y, but the trained steppers zero-pad y in every
convolution, so a rollout grows a seam at the y edges: on `dft_b` the jump
across the y boundary is 3.6-5x the truth's and the edge bands are
over-smoothed. The top-level `periodic_y` (in `eval.yaml` for the `stepper`
block and in `comparison.yaml` for `scripts/surrogate_comparison/run_models.py`,
both `false` by default, but `true` for DFT models through `model_defaults`,
below) fixes this at inference only, without retraining:
`load_model(..., periodic_y=True)` in `scripts/utils/eval_common.py` calls
`neural_surrogates.periodic.make_periodic_y(model)`, which pads y circularly in
every 3-D convolution (z and x stay zero-padded) and computes the SDF geometry
features on a y-periodic mask.

Measured on the full 10-sample, 119-step `dft_b` rollout on
`pyudales_realistic`: the seam excess drops from 3.64/4.98/3.42 to
0.79/0.87/0.92 (truth 0.77/1.04/0.87), the edge-to-interior fluctuation ratio
goes 0.84 -> 0.98, the edge-band RMSE at lead 10 drops 8 %, the interior is
unchanged, and the TKE RMSE goes 0.433 -> 0.415. The patched model is
shift-equivariant in y (relative error under a 16/64-cell y-roll 2-4 % -> <0.1 %).
Padding the input periodically once, or rolling and blending predictions, were
tried and dropped.

`run_models.py` records the setting as `periodic_y: true` per label in
`models.yaml` and as a `periodic_y` attr (1) on each rollout;
`evaluate_stepper.py` adds a `periodic_y` column (1) to `metrics.csv`. Both
write nothing extra when it is off.

Supported: `TadpoleTimeStepper` and `TadpoleAE` (global `spatial_mode`, or
local with one crop spanning y), `P3D` without shifted windows on y,
`UNetConvNeXt`, `SimpleConv`, and LoRA-wrapped convs. The `local_fno` and
`ssrolling` baselines built with `y` in `periodic_axes` are already periodic
and come back unchanged; built without it, they raise. `UPT`, the latent
generator and `DomainDecomposed` raise: `make_periodic_y` refuses any model it
cannot make periodic rather than half-patching it. For the Tadpole models
`ny` must be a multiple of 16 in global mode, and in local mode one crop must
span y (`ny` equal to the crop's y size); halo mode raises. Window attention (the Tadpole AE's and `P3D`'s) still
zero-pads its token grid and the Tadpole latent transformer keeps its absolute
positions; both were measured harmless on `dft_b`. SDF features passed in by a
caller are used as given, so compute them with the patched model (its
`_sdf_features`) or `sdf_features(..., periodic_y=True)`, not from a dataset. The patch costs about 5 %
per step on `dft_b` (0.238 -> 0.251 s/step on an RTX 3090, 10 warm steps). It
is applied by these two evaluation scripts and by `NeuralSurrogateForwardModel`
(`model.forward_model.periodic_y`, see "New geometries"): not in training, not in
`evaluate_autoencoder.py` / `evaluate_latent_generator.py` (single-frame
reconstructions and generated fields, where the rollout seam does not arise;
the latent generator raises anyway, so a generative cold start stays
non-periodic).

#### Per-architecture defaults (`model_defaults`)

Both evaluation configs (`eval.yaml`, `comparison.yaml`) carry a
`model_defaults` block that overrides the top-level `inlet_turbulence` and
`periodic_y` per architecture, keyed by the class name of a model's
`architecture._target_` (`model_settings` in `scripts/utils/eval_common.py`):

```yaml
model_defaults:
  TadpoleTimeStepper:  # DFT
    inlet_turbulence: {enabled: true, mode: replace}
    periodic_y: true
```

So every DFT (`dft_b_*`, `dft_s_*`) runs y-periodic with the truth's inlet
forcing in place of its own inlet fluctuations, while the baselines keep the
run-level settings (off). Precedence: run level < `model_defaults` < a
`run_models.py` `models` entry's own keys. A misspelt key raises.
`model_defaults=null` runs every model on the run-level settings (`{}` does
not clear it: Hydra merges a dict override); to change one key, override it,
e.g. `model_defaults.TadpoleTimeStepper.periodic_y=false`. Because inlet
turbulence is on, a DFT can only be evaluated on a corpus generated with it
(the real corpora are), and periodic y needs `ny` a multiple of 16.

---

## Part D — Running the surrogate as a forward model

### 12. `NeuralSurrogateForwardModel`

[libs/neural-surrogates/src/neural_surrogates/forward_model.py](../libs/neural-surrogates/src/neural_surrogates/forward_model.py)

A trained one-step network is wrapped as a
[`BaseForwardModel`](../src/pyurbanair/base_forward_model.py) so it slots
into the ensemble / ESMDA machinery as a fourth backend alongside pylbm,
pyudales and pypalm. `run_single(state, params, sim_name)` rolls the
network autoregressively and returns an `xarray.Dataset` over `time` on a
regular cell-centered grid with coords `(z, y, x)` — so `solver_name:
pylbm` (the regular-grid observation mapping) applies regardless of the
spin-up backend.

Everything describing the trained network is read from a **`model_dir`** —
the folder `train.py` writes (§10):

| Read from | Supplies |
|---|---|
| `model_dir/config.yaml` → `architecture` | the network to rebuild |
| `model_dir/config.yaml` → `dataset.state_vars` / `param_vars` | channel & parameter ordering (`param_vars: null` → read from the first training param file) |
| `model_dir/weights.pt` | trained parameters |
| `dataset.root_dir/config.yaml` → `domain` | the **trained domain** the requested grid is checked against (for a random-geometry corpus this is the case template, not any trajectory's grid: pass `trained_domain` explicitly) |
| `dataset.root_dir/config.yaml` → `time.output_frequency` | the **trained step size** (one network step) |

Each can still be overridden explicitly (handy for tests), but the normal
path is to only set `model_dir`.

Key behaviours:

| Concern | Behaviour |
|---|---|
| **Trained step size** | The network always advances at its trained cadence (`trained_output_frequency`). To honour a requested `output_frequency` that differs, the rollout emits a frame at the internal step closest to each requested output time — so the result lands on the requested grid whether or not the two cadences divide evenly. A requested cadence *finer* than the trained step (the surrogate can't emit between steps) raises. |
| **Domain check** | The requested `(nx, ny, nz, bounds)` must equal `trained_domain`; a mismatch raises (the network only applies to its training grid). A network with `domain_flexible = True` (`DomainDecomposed`, `TadpoleTimeStepper`, which pads to its tile multiple and crops back) runs any grid whose cell spacing `(hi - lo) / n` matches `trained_domain`'s per axis. |
| **Spin-up / collocation** | With `spinup_source: forward_model` a cold start (`state is None`) is bootstrapped by `spinup_forward_model` — the CFD backend that generated the training data — whose final field seeds the rollout. Because the training data is collocated to cell centers (pyudales' staggered C-grid → `xt/yt/zt`; §1), the spin-up field is collocated the same way and renamed to `(z, y, x)` *before* it reaches the network, so the inputs match what it trained on. Warm starts (a `state` is passed) skip spin-up; collocation is idempotent, so the surrogate's own regular-grid output passes through unchanged. `disable_spinup()` propagates to the backend. With `spinup_source: training_data` the surrogate runs **no** spin-up of its own — the caller must supply warm-start states (see below), so a cold start (`state is None`) raises. With `spinup_source: generative` a cold start is **sampled** from a trained latent generator conditioned on the member's current parameters (Part I, §40), optionally followed by `generative_spinup.spinup_time` seconds (default `0`, leaving existing runs byte-identical) of surrogate rollout; the CFD backend is neither built nor run. With `spinup_source: cold_start` a cold start rolls the surrogate itself from a zero velocity field (grid + obstacle mask built from `stl_path`) for `spinup_time` seconds under the constant `t=0` inflow before the recorded window starts; no CFD backend is built or run. |
| **Geometry** | When `stl_path` is set the geometry channel is voxelised from the STL onto the grid ([geometry.py](../libs/neural-surrogates/src/neural_surrogates/geometry.py)); otherwise it falls back to the non-zero-state convention used by `TransitionDataset`. A watertight STL is classified by `mesh.contains`; a non-watertight one (city meshes: open-bottomed buildings on a ground plane) by `evaluation.turbulence.stl_solid_mask` (vertical rays: a cell is solid when its centre is at or below the highest hit, as pylbm and PALM voxelise and the metrics count; no overhangs). |
| **Parameters** | Time-varying inflow params are interpolated onto the start of each internal step, `k · trained_output_frequency` (§1, parameter time convention), in the trained `param_vars` order; scalar params are broadcast. |
| **State history** | `num_history_steps` (`H`) is read **off the built network** — there is no forward-model config knob. The rollout buffer is `(B, H·C, *grid)`, oldest first; each step feeds it to the net, appends the `(B, C, *grid)` prediction, drops the oldest frame, and **emits the prediction** rather than the wider buffer. `_output_schedule()` (`n_internal`, `emit_steps`) is unchanged, so a history rollout emits exactly as many frames as an `H=1` one and substepping stays orthogonal. At `H=1` it is the historic loop, tensor for tensor. Seeding policy below. |

`NeuralSurrogateEnsembleForwardModel`
([ensemble_forward_model.py](../libs/neural-surrogates/src/neural_surrogates/ensemble_forward_model.py))
clones each member by sharing the (stateless) network and cloning the
spin-up backend into its own experiment directory via that backend's
`create_new_forward_model` helper.

**Seeding a history-conditioned rollout.** `_get_template_and_initial_state`
returns a single snapshot at `H=1`, as always; at `H>1` it returns the same
template but with a `time` dimension of length `H` (oldest first), and
`_stack_history` is the only reader of the whole window — `_build_geometry`
and `_assemble_output` already reduce a template with `isel(time=-1)`. What
lands in the window is decided by `_history_window`:

- the field carries `≥ H` time frames → the **last `H`**, oldest first;
- fewer than `H` (or no `time` dim at all) → the **oldest available frame
  is repeated** to fill the buffer, with a `RuntimeWarning` emitted **once
  per process** (an ESMDA run would otherwise print it per member per
  window).

Repeat-seeding is correct but degraded — the first predictions see a
frozen, zero-tendency history — so treat the first `~H` frames of such a
rollout as transient. Two operational cases hit it:

- **A CFD cold start.** A spin-up backend configured with
  `simulation_time = output_frequency` hands over exactly one post-spin-up
  frame, so any `H>1` takes the repeat path. Raise the spin-up backend's
  `simulation_time` to at least `H · output_frequency` and the surrogate
  picks up the last `H` frames of its trajectory automatically.
- **A short ESMDA window.** Windows after the first warm-start from the
  previous window's forecast; a window shorter than `H` output frames
  carries fewer than `H` of them, so the oldest is repeated again. Keep
  `simulation_time / output_frequency ≥ num_history_steps` per
  assimilation window.

`NeuralSurrogateEnsembleForwardModel` needed no functional change: both
`_spinup_templates` and `_warm_start_templates` already hand the forward
model the member's *whole* state, `time` dimension included, and let it
reduce the window — so a per-member `state_{i}.nc` may now legitimately
hold several time steps.

### Config and usage

[configs/model/neural_surrogate.yaml](../configs/model/neural_surrogate.yaml)
mirrors the other `configs/model/*.yaml` files (`name`, `solver_name`,
`forward_model`, `ensemble_model`, `prepare`). `forward_model` points at a
`model_dir` and uses `_recursive_: false` so the surrogate fills in
`n_state_channels` / `n_params` and builds its spin-up backend itself.
`prepare` runs `prepare_neural_surrogate`, which compiles/preprocesses the
spin-up backend (a no-op for `training_data` and `generative`).
`default_params` gives constant fallbacks for trained parameters a caller
omits (DA varies only the inflow, but a uDALES-trained net also expects
`pressure_gradient_magnitude`). `rollout_batch_size` caps the members rolled
through the network in one batched pass. `amp_dtype: bfloat16` runs each step
under `torch.autocast`, as the trainer's `amp_dtype` does: weights, geometry
features and the state carried between steps stay in `dtype`, the activations
drop to half precision. It roughly halves the memory of one step on a large
grid (the limit on a single GPU, since one member is one batched pass); the
default `null` runs in full precision.

Select it like any backend:

```bash
pixi run -e dev python scripts/run_smoother.py \
    model@assim_model=neural_surrogate \
    assim_model.forward_model.model_dir=model_weights/p3d_barcelona \
    assim_model.forward_model.spinup_source=forward_model
```

**Spin-up sources.** `forward_model` runs the CFD backend; `generative`
samples the cold start (§40). `training_data` (the config default) has **no**
cold start of its own: the caller must hand every member a warm-start state,
or the run raises. The helpers that build those states (the last `H` frames of
a training sample per member, streamed to disk, and the prior inflow anchored
to that sample's final value) are in
[`neural_surrogates.training_spinup`](../libs/neural-surrogates/src/neural_surrogates/training_spinup.py),
configured by the model-level `training_data_spinup` block, but the current DA
scripts do not call them (the archived `run_esmda.py` did), so use
`forward_model` or `generative` with them.

**New geometries.**
[configs/model/neural_surrogate_generative.yaml](../configs/model/neural_surrogate_generative.yaml)
builds on `neural_surrogate.yaml` (a Hydra default in the same group) and runs
a domain-flexible stepper on any STL: `model.stepper_dir` (default
`dft_b_realistic`) cold-started by the generator `model.generator_dir`
(default `lg_b_realistic`, decoded with `local_blend`), with no template
(`allow_unseen_geometry`) and the mask from `geometry.stl_path`. It states the
stepper's trained grid (4 m, 5 s) itself, because the artifact's
`dataset.root_dir` points at the training machine; a stepper with another
step or spacing needs `model.forward_model.trained_output_frequency` /
`trained_domain` too (a step that contradicts the one the artifact's training
data states raises). The `domain` is the crop
window in the STL's frame at 4 m spacing (any extent; the corpus was 128 m
high);
`time.output_frequency` must be ≥ 5 s (a coarser one is emitted at the nearest
step) and `time.spinup_time` only places the rollout on the inlet
turbulence's clock. The case's other keys (`case_dir`,
sensors) are not read. Leave flat ground around the buildings, as the corpus
had (64 m on every side, `geometry.*_padding` in
`configs/surrogate/generate_data.yaml`): the inlet turbulence is only put on
the building-free columns at the inflow face.

Two inference-time options of the evaluation scripts are available here too,
off by default: `model.forward_model.periodic_y=true` (§ "Inference-time
y-periodicity"; `ny` a multiple of 16 for the default global-mode stepper) and
`model.forward_model.inlet_turbulence.enabled=true` (§ "Inference-time inlet
turbulence"; the block defaults to `mode: replace`, `apply: output` and the
default stepper corpus' digital filter, 48/24/24 m length scales, not
`flow.inlet_turbulence`). With no corpus to replay, the forcing is built by
`InletTurbulence.from_inflow` from the run's grid, geometry and inflow params
(a `vertical_inflow_exponent` param sets the profile's alpha): a fresh stream
per member, seeded by `(seed, member index)`, on a clock that starts the
rollout at `time.spinup_time`. `workflows/surrogate_forward_workflow.sh` runs it and
draws the `forward_workflow.sh` figures and viewer:

```bash
bash workflows/surrogate_forward_workflow.sh case=barcelona   # a 4 m case
bash workflows/surrogate_forward_workflow.sh \
    geometry.stl_path=path/to/city.stl \
    domain.nx=176 domain.ny=176 domain.nz=32 \
    'domain.bounds=[[0,704],[0,704],[0,128]]'
```

On Snellius, `job_scripts/snellius/surrogate_forward_workflow_gpu.slurm` runs
it on one H100 with the same overrides. The HTML viewer refuses frames over
8M cells, so on a city-scale grid the workflow stops after the figures.

### Extending

- **New architecture**: add a module under
  [libs/neural-surrogates/src/neural_surrogates/architectures/](../libs/neural-surrogates/src/neural_surrogates/architectures/),
  re-export it from
  [architectures/__init__.py](../libs/neural-surrogates/src/neural_surrogates/architectures/__init__.py)
  and the top-level
  [neural_surrogates/__init__.py](../libs/neural-surrogates/src/neural_surrogates/__init__.py)
  (for a flat `_target_`), and add `<family>_<size>` entries to
  [architectures.yaml](../configs/surrogate/architectures.yaml). The
  `Trainer` does not need to change as long as the model accepts
  `(state, params, geometry)`.
- **New optimizer / loss / loader**: change the `_target_` (and kwargs) in
  [training.yaml](../configs/surrogate/training.yaml) or on the CLI.
- **New trainer behavior** (schedulers, checkpointing, logging): extend
  `Trainer` and point `trainer._target_` at it.

---

## Part E — Domain decomposition (two-level, Recommendation A)

A learned one-step surrogate whose **spatial decomposition lives inside the
model**. Instead of one network spanning the whole grid, a two-level
overlapping decomposition splits the domain into a uniform batch of
overlapping patches, runs a shared per-patch *fine* net, and stitches the
patch outputs back together with a partition-of-unity (PoU) blend — while a
small *coarse* net supplies global context. The design (companion PDF §2 +
§5, Algorithm 1) is described in
[archive/dd_implementation_plan.md](archive/dd_implementation_plan.md).

The point of the decomposition is **grid flexibility**: because the model
tiles a fixed patch size, one trained instance runs on any global grid that
shares its training cell spacing (§16) — the global grid becomes a free
parameter.

### 13. The two-level update (Algorithm 1)

[libs/neural-surrogates/src/neural_surrogates/architectures/domain_decomposed.py](../libs/neural-surrogates/src/neural_surrogates/architectures/domain_decomposed.py)

`DomainDecomposed.forward(state, params, geometry) -> state_next` is one step
of Algorithm 1, executed entirely on full-grid tensors:

1. **Coarse step (global context).** Average-pool the state
   (`dd.restrict_coarse`, factor `coarsen_factor`) and the geometry mask
   (`dd.restrict_coarse_geom`, `any_fluid` by default — a coarse cell is
   fluid if *any* fine cell in its window is, keeping thin corridors visible),
   run the small dedicated `coarse_net` (a residual `UNetConvNeXt`), and
   trilinearly `prolong` the result back to the fine grid. This is the global
   *context* field `C`.
2. **Fine step.** Tile state, geometry and `C` into a uniform batch of
   overlapping **extended (halo) blocks** of edge `n + 2h`
   (`dd.restrict` — pad each axis to a multiple of `interior_size = n`, then
   add `halo = h` on every side). Append the per-patch positional encoding
   (`dd.positional`). The shared `fine_net` (residual `UNetConvNeXt`) runs
   **once** on the whole patch batch and predicts a residual per patch; the
   context + positional channels enter the stem **raw** through the widened
   `extra_in_channels` path (§14). Each sample's `params` are broadcast to all
   its patches.
3. **Merge.** Crop each patch output to the `(n + 2·taper)` PoU footprint,
   window-blend back to the full grid (`dd.extend_merge`, `Σ wᵢ ≡ 1`), crop
   to the original shape, apply the optional divergence projection
   (`divergence_projection`, default **off** — currently an identity stub
   pending Eq 8), and **zero obstacle cells** with the geometry mask.

The decomposition operators are pure torch in
[decomposition.py](../libs/neural-surrogates/src/neural_surrogates/decomposition.py)
(`DomainDecomposition`): `restrict` / `restrict_coarse` / `restrict_coarse_geom`
/ `prolong` / `positional` / `extend_merge` / `neighbor_indices`. There is **no
I/O** there — everything is tensor bookkeeping so it can sit inside the model.
A small per-shape `_Plan` (tiling counts, padding, PoU window, positional
encoding) is built lazily and cached per `(grid, device, dtype)`, so a change
of grid size simply rebuilds the plan.

**PoU windows.** Strict-`n` interiors are disjoint and give no blend, so the
merge uses a slightly larger `(n + 2·taper)` footprint carrying a separable
Hann taper (overlap `2·taper`), scatter-added into the padded grid and
normalised by the overlap-sum so `Σᵢ wᵢ ≡ 1` everywhere. `taper ≤ halo` so the
PoU band lies inside the extended block.

### 14. The `extra_in_channels` widening of `UNetConvNeXt`

[unet_convnext.py](../libs/neural-surrogates/src/neural_surrogates/architectures/unet_convnext.py)

`UNetConvNeXt` gained `extra_in_channels: int = 0` and a
`forward(..., extra=None)` argument. When set, the stem widens to
`n_state_channels + 1 + extra_in_channels` and `extra` is concatenated
**after** the geometry mask, **raw** — no standardisation, no geometry masking
— so the DD wrapper can feed per-patch context (`C`) and positional encodings
straight in. The fine net is built with
`extra_in_channels = n_state_channels + n_pos`; the coarse net takes none.

The default `0` / `None` keeps the stem (and the whole state dict)
**byte-identical** to a model built without the argument, so pre-existing
`UNetConvNeXt` checkpoints still load. `set_normalization` on the wrapper
forwards the train-split statistics to **both** inner nets (a no-op for a net
built with `normalize=False`).

`DomainDecomposed` also accepts `num_history_steps` (§7) — so a Hydra node
carrying the canonical key instantiates, and the trainer / forward model can
read the attribute uniformly — but raises `NotImplementedError` for anything
but `1`: the patch tiling, the coarse average-pooling and the fine-net
chunking all assume `C` state channels per block, and the fine net's
`extra_in_channels = n_state_channels + n_pos` context contract is written
against a single frame. The key is deliberately **not** forwarded to the
sub-nets, so `fine_net.num_history_steps == 1`. For `H>1` use a plain
next-step architecture; `PatchTransitionDataset` rejects
a history window too (§6). `TadpoleTimeStepper` (§31) rejects it for the same
class of reason — its frozen, pre-trained AE encodes exactly `C` state
channels (plus the geometry block) per crop.

### 15. The key design property — it's a drop-in architecture

The decomposition is **embedded inside the model**: `DomainDecomposed.forward`
takes and returns **full-grid** tensors with exactly the
`forward(state, params, geometry) -> state_next` contract every other
architecture (§7) obeys. As a consequence:

- it trains with the **existing `Trainer` on the existing `TransitionDataset`**
  under a plain `MSELoss` on the merged prediction (no trainer or dataset
  changes — verified; this is the primary, validated milestone);
- it runs through the existing `NeuralSurrogateForwardModel` / ensemble /
  ESMDA path (§12) unchanged, save for the relaxed domain check of §16.

It is exported from
[architectures/__init__.py](../libs/neural-surrogates/src/neural_surrogates/architectures/__init__.py)
and the top-level
[neural_surrogates/__init__.py](../libs/neural-surrogates/src/neural_surrogates/__init__.py)
(`DomainDecomposed`, plus `DomainDecomposition` and `DomainDecompositionLoss`),
so its `_target_` is the flat `neural_surrogates.DomainDecomposed`.

### 16. Flexible grid at inference

[forward_model.py](../libs/neural-surrogates/src/neural_surrogates/forward_model.py)

`DomainDecomposed` advertises `domain_flexible = True`, as does
`TadpoleTimeStepper` (every spatial mode zero-pads to its tile multiple, 16 in
`global`, and crops back; the `pyudales_realistic` steppers trained on 72
distinct grid shapes, all at 4 m).
The forward model's
`_check_domain` detects this (`getattr(self.model, "domain_flexible", False)`)
and switches to a **cell-spacing** invariant (`_check_domain_flexible`): the
requested and trained `(dx, dy, dz) = (hi − lo) / (nx, ny, nz)` must agree per
axis, but `nx/ny/nz` and the absolute bounds are otherwise free. The trained
global grid is no longer required — only the spacing. Every non-flexible model
keeps the strict `nx/ny/nz` + bounds equality check verbatim. `rollout_batched`
and the rest of the forward-model path are unchanged.

### 17. Periodicity

Global periodicity is configured once, on the decomposition, via
`decomposition.periodic_axes` in `(z, y, x)` order. The lab default is
**y-periodic** `[false, true, false]` (uDALES runs are spanwise-periodic; x
inflow-outflow and z ground/top are not). On a periodic axis:

- the **halo fill** wraps circularly (`F.pad(mode='circular')`) instead of
  using `boundary_mode`;
- the **PoU overlap wraps around** the domain — the `taper` overhang of the
  boundary tiles is wrap-added onto the opposite end before normalisation, so
  `Σᵢ wᵢ ≡ 1` holds *across the seam* and the merge is seamless (C0-continuous)
  there;
- the **positional encoding** uses a periodic signal
  (`sin(2π·wrapped_coord / g)`) instead of the signed wall-distance ramp, so a
  tile against the seam is not told it sits against a wall;
- `interior_size` must **divide** the periodic axis length exactly (periodic
  axes are not padded — padding would corrupt the ring length).

The **inner nets are NOT given `periodic_axes`** (the wrapper forces
`periodic_axes=()` on both): patch interiors are not periodic, and all global
periodicity is handled by the DD halo fill.

### 18. Two training paths

**(a) Drop-in path (primary, validated).** The existing
[`Trainer`](../libs/neural-surrogates/src/neural_surrogates/training/standard.py) +
[`TransitionDataset`](../libs/neural-surrogates/src/neural_surrogates/datasets/transition.py) +
`MSELoss` on the full merged prediction (§15). Nothing about §10 changes; this
is milestone 1.

**(b) Patch-based Eq (9) objective.** The four-term loss of companion PDF §2.7
in
[dd_loss.py](../libs/neural-surrogates/src/neural_surrogates/dd_loss.py)
(`DomainDecompositionLoss`):

| Term | Weight | Computed on |
|---|---|---|
| **one-step** | `1` | MSE of the *merged* next-state vs ground truth on fluid cells |
| **interface** | `λ_if = 0.1` | disagreement of adjacent patches' `(n+2·taper)` PoU blocks on their `2·taper` overlap band (`+z/+y/+x` faces, each shared band once; periodic wrap via `neighbor_indices`) |
| **divergence** | `λ_div = 0.01` | squared `∇·u` (central differences, `dx = 1`) of the merged velocity channels on fluid cells |
| **coarse** | `λ_c = 1.0` | MSE of `coarse_pred` vs `restrict_coarse(target)` |

The loss consumes the `info` dict returned by
`DomainDecomposed.forward(..., return_intermediates=True)` (`coarse_pred`,
`patch_pred` — the per-patch PoU blocks before windowing —, `context`,
`num_patches`, `dd`) alongside the merged prediction.

[`PatchTrainer`](../libs/neural-surrogates/src/neural_surrogates/training/patch.py)
mirrors `Trainer` (device handling, best-checkpoint saving) but trains on
**full-field** `TransitionDataset` batches via `return_intermediates=True`.
**Why full fields rather than per-patch items?** The interface and divergence
terms couple *neighbouring* patches; an isolated patch item cannot supply its
neighbours' predictions (they may land in a different minibatch, or be absent),
so those terms are only well-defined when the whole field — hence every
patch — is present each step.

[`PatchTransitionDataset`](../libs/neural-surrogates/src/neural_surrogates/datasets/patch.py)
is a **new** dataset that reads the **same on-disk `training_data/` layout**
(§1) but yields one sample per spatial patch: it subclasses `TransitionDataset`
to reuse its file walking, parameter loading and lazy two-snapshot reads, and
returns the extended block, its interior delta target, the patch geometry /
positional / neighbour table, and the (global, per-`(traj, t)`) coarse fields.
It is suited to one-step delta-only patch training; the coupled
interface/divergence terms still need `PatchTrainer`'s full-field path.
**`K = 1` is the supported patch path** — a `K > 1` patch pushforward needs the
full PoU merge (a patch's halo at `t+1` depends on its neighbours' interiors),
which only the model owns.

### 19. Config

No shipped config uses domain decomposition: the `domain_decomposed` presets
and the `mode` group went with the archived setup. A `DomainDecomposed` node
takes `_recursive_: false` and `_convert_: all` (the nested `decomposition` /
`fine_net` / `coarse_net` are plain kwarg dicts, not `_target_` nodes; the
wrapper builds `DomainDecomposition` / `UNetConvNeXt(**...)` itself).
`extra_in_channels`, `residual=True` and the inner-net `periodic_axes=()` are
fixed by the wrapper and must not be set; global periodicity lives under
`decomposition.periodic_axes`, and `interior_size` must divide every periodic
axis. `DomainDecompositionLoss` cannot be driven by the generic `Trainer` (its
`forward` signature differs from an element-wise loss), so the patch path
pairs it with `PatchTrainer`; both trainers share `BaseTraining`.

### 20. File map

| Piece | File |
|---|---|
| `DomainDecomposition` (operators, PoU, periodic wrap, positional, coarse pool/prolong) | [decomposition.py](../libs/neural-surrogates/src/neural_surrogates/decomposition.py) |
| `DomainDecomposed` (Algorithm 1; `domain_flexible`; `return_intermediates`) | [architectures/domain_decomposed.py](../libs/neural-surrogates/src/neural_surrogates/architectures/domain_decomposed.py) |
| `UNetConvNeXt` `extra_in_channels` widening | [architectures/unet_convnext.py](../libs/neural-surrogates/src/neural_surrogates/architectures/unet_convnext.py) |
| `PatchTransitionDataset` (per-patch dataset, same on-disk layout) | [datasets/patch.py](../libs/neural-surrogates/src/neural_surrogates/datasets/patch.py) |
| `DomainDecompositionLoss` (Eq 9, four terms) | [dd_loss.py](../libs/neural-surrogates/src/neural_surrogates/dd_loss.py) |
| `PatchTrainer` (full-field Eq-9 training) | [training/patch.py](../libs/neural-surrogates/src/neural_surrogates/training/patch.py) |
| Spacing-invariant domain check (`domain_flexible`) | [forward_model.py](../libs/neural-surrogates/src/neural_surrogates/forward_model.py) |
| Tests | [test_decomposition.py](../tests/neural_surrogates/test_decomposition.py), [test_domain_decomposed.py](../tests/neural_surrogates/test_domain_decomposed.py), [test_unet_convnext_extra_channels.py](../tests/neural_surrogates/test_unet_convnext_extra_channels.py), [test_patch_transition_dataset.py](../tests/neural_surrogates/test_patch_transition_dataset.py), [test_dd_loss.py](../tests/neural_surrogates/test_dd_loss.py), [test_dd_forward_model_flexible.py](../tests/neural_surrogates/test_dd_forward_model_flexible.py) |

---

## Part F — Parameter-efficient fine-tuning (LoRA / PEFT)

Take an already-trained next-step surrogate (focus: `P3D`, but
architecture-agnostic), inject LoRA adapters, train **only** the adapter weights
on new data with the existing `Trainer`, and export a fine-tuned `model_dir`
that drops into `NeuralSurrogateForwardModel` unchanged. This is plan 01 of
the [surrogate plans](plans/implemented/neural_surrogates/00_master_plan.md); `method: full` (and the stepper's
`init_weights` warm start) remain for full-weight fine-tuning.

### 21. `neural_surrogates.finetuning`

[libs/neural-surrogates/src/neural_surrogates/finetuning/](../libs/neural-surrogates/src/neural_surrogates/finetuning/)
wraps HF **PEFT** — the single LoRA stack for the whole repo (the Tadpole and
BaLoRA plans reuse it). `peft` is a **lazy import** inside the submodules, so
`import neural_surrogates` stays free of the transformers/accelerate stack; it is
declared in the pixi `neural-surrogates` feature and as the package
`[finetuning]` extra.

| Symbol | Role |
|---|---|
| `inject_lora(model, *, rank, alpha, dropout, target_modules, variant, modules_to_save, fused_forward)` | `get_peft_model(model, LoraConfig(...))`. Turns off PEFT's cast of each LoRA input to the adapter dtype: under bf16 autocast that cast only made an fp32 copy and a second saved bf16 copy of every adapted layer's input (bit-identical results without it, ~13 % less DFT peak memory). `variant="balora"` raises `NotImplementedError` (plan 04). Returns a `PeftModel` whose forward preserves our `(state, params, geometry, geom_features)` contract and forwards attribute access (e.g. `n_geom_feature_channels`) to the base model. `fused_forward=True` (`lora.fused_forward`, default false) runs each adapted Linear/Conv3d as one call with the merged weight `W + scaling·B@A` instead of PEFT's `base(x) + B(A(x))·scaling`: the same function up to rounding, same keys/adapter/merge; dropout, variants, LoRA bias and grouped convs fall back to PEFT. |
| `merge_to_state_dict(peft_model)` | `merge_and_unload()` on a **deepcopy** → a plain, full base-architecture state dict (no `lora_*` keys), byte-loadable into a fresh architecture. The ESMDA-critical export. |
| `save_adapter` / `load_adapter` | PEFT adapter checkpoint I/O (`adapter_model.safetensors` + `adapter_config.json`). |
| `resolve_target_modules(model, *, preset, target_modules)` | Explicit `target_modules` (regex/list) wins; else the per-architecture `preset`. |
| `all_adaptable_module_names(model)` | Every LoRA-adaptable `nn.Linear`/`nn.Conv3d` leaf, used by the `all` preset. |

**P3D target presets** ([targets.py](../libs/neural-surrogates/src/neural_surrogates/finetuning/targets.py), derived by enumerating `P3D(...).net.named_modules()`):

- `attention` (default) — the transformer-block Linears: `attn.qkv`,
  `mlp.fc1/.fc2`, per-block adaLN `adain_*.linear`, and the outer
  `mlp_scale_bias`.
- `attention+conv` — the above plus the 3×3×3 downsample convs
  (`down*_*.body.*`).
- `all` — every adaptable leaf.

**Conv gotcha (verified, peft 0.19).** LoRA on a **1×1×1** Conv3d crashes at
merge time (`get_delta_weight` reuses the Conv2d squeeze path), and a **grouped**
Conv3d requires `rank % groups == 0` at inject time. Both classes are excluded
from the presets and from `all_adaptable_module_names`, so the auto presets
always inject *and* merge cleanly (P3D's `reduce_chan_level*` 1×1 convs are
dropped; UNetConvNeXt's depthwise convs are dropped). Target one explicitly via
`lora.target_modules` (divisible rank, never merged) only if you must.
`param_to_scalar` (P3D's native-conditioning head) is excluded too — train it
fully via `lora.modules_to_save: [param_to_scalar]` instead.

### 22. `BaseTraining.weights_transform`

The trainer writes best-val `weights.pt` on every improvement. A LoRA run's
in-loop `state_dict()` is the *wrapped* (base + adapter) dict, which a crash
mid-training would leave behind in a format `NeuralSurrogateForwardModel` can't
load. The optional `weights_transform` callable (default `None` → byte-identical
old behavior) is applied when persisting best weights; a LoRA fine-tune
passes `merge_to_state_dict`, so the on-disk `weights.pt` is **always** a plain
merged dict. When it is set, `BaseTraining` also keeps the best-val *wrapped*
state in RAM and restores that (not the on-disk merged form) into the model at
the end of `fit()`.

**Resume-safety.** The best-val wrapped snapshot is also persisted into
`checkpoint.pt` (`best_model_state`) and recovered on resume, so a resumed run
that never beats the pre-resume `best_val` still restores the *true* best at the
end of `fit()` — otherwise the caller's final `save(merge(...))` would clobber the
on-disk best with last-epoch weights. `fit()` exposes `restored_best_weights`;
`_save_lora` in [tasks.py](../scripts/utils/tasks.py) only overwrites `weights.pt`
when it is `True` (else it keeps the trainer's on-disk best). `merge_to_state_dict` returns
**CPU** tensors, so the per-improvement deepcopy+merge retains no GPU memory and
`weights.pt` is device-agnostic.

The disk-best score guard also applies to plain training, including latent flow
matching; it is not limited to `weights_transform` runs.

### 23. Config + script

`train.py --config-name surrogate/finetune_stepper`
([finetune_stepper.yaml](../configs/surrogate/finetune_stepper.yaml),
`task: finetune_stepper`, built by `_finetune_stepper` in
[tasks.py](../scripts/utils/tasks.py)):

1. Load `<pretrained_dir>/config.yaml`; take its `architecture` node and its
   dataset `state_vars` / `sdf_features` / `sdf_clamp_cells` (and
   `param_vars` / `num_history_steps` unless set) as the fine-tune dataset's.
2. Build the fine-tune `TransitionDataset`s (`dataset.root_dir`: the new
   data), instantiate the architecture and load `weights.pt`. With
   `recompute_normalization: true` install the new data's stats; otherwise
   keep the pretrained ones.
3. `method: full` trains every weight from there. `method: lora` freezes the
   model and `inject_lora`s the `lora:` block (`variant`, `rank`, `alpha`,
   `dropout`, `target_preset`, `target_modules`, `modules_to_save`) and
   unfreezes the optional `trainable_modules` (dotted module paths, trained
   fully; absent: none); the optimizer gets only the trainable parameters and
   the trainer `weights_transform=merge_to_state_dict`.
4. After `fit()` (LoRA): `save_adapter` → `<name>/adapter/`, then overwrite
   `weights.pt` with the merged plain dict (and `best_val.json`) **only when
   `trainer.restored_best_weights`**, else keep the trainer's on-disk best
   (§22).

```bash
pixi run -e dev python scripts/surrogate/train.py --config-name surrogate/finetune_stepper \
    pretrained_dir=model_weights/p3d_xie_and_castro name=p3d_ft_barcelona \
    dataset.root_dir=training_data/pylbm_barcelona lora.rank=32 lora.target_preset=attention
```

### 24. Artifact layout + ESMDA compatibility

```
model_weights/<name>/
  config.yaml           # pretrained architecture + fine-tune dataset + pretrained_dir
  weights.pt            # full MERGED plain state dict — ESMDA loads this, unchanged
  adapter/
    adapter_model.safetensors   # PEFT adapter (small, portable)
    adapter_config.json
  checkpoint.pt, metrics.csv, best_val.json   # training-loop artifacts
```

`weights.pt` is indistinguishable from a fully trained model, so
[§12](#12-neuralsurrogateforwardmodel) works with **zero changes**: the fine-tune
`config.yaml` presents the same top-level keys the loader reads (`architecture`,
`dataset.state_vars/param_vars/root_dir`), with `dataset.root_dir` pointing at the
fine-tune data (that *is* the domain the fine-tuned model targets).

### 25. File map

| Piece | File |
|---|---|
| `inject_lora` / `merge_to_state_dict` / `save_adapter` / `load_adapter` | [finetuning/inject.py](../libs/neural-surrogates/src/neural_surrogates/finetuning/inject.py) |
| `resolve_target_modules` / presets / `all_adaptable_module_names` | [finetuning/targets.py](../libs/neural-surrogates/src/neural_surrogates/finetuning/targets.py) |
| `weights_transform` hook + resume-safe best-val restore | [training/base.py](../libs/neural-surrogates/src/neural_surrogates/training/base.py) |
| Shared loader + normalization helpers | [training/data_utils.py](../libs/neural-surrogates/src/neural_surrogates/training/data_utils.py) |
| Config | [configs/surrogate/finetune_stepper.yaml](../configs/surrogate/finetune_stepper.yaml), [finetune_dft.yaml](../configs/surrogate/finetune_dft.yaml) (§32b) |
| Run script | [scripts/surrogate/train.py](../scripts/surrogate/train.py) (`task: finetune_stepper`) |
| Tests | [test_lora_finetuning.py](../tests/neural_surrogates/test_lora_finetuning.py), [test_base_training_weights_transform.py](../tests/neural_surrogates/test_base_training_weights_transform.py) |

---

## Part G — Autoencoder (foundation-model) pre-training (Tadpole)

Pre-train a **Tadpole-style (V)AE** on flow snapshots as pure representation
learning — **no** next-step objective. This is plan 02 of the
[surrogate plans](plans/implemented/neural_surrogates/00_master_plan.md): the autoencoder wrapper, a
single-snapshot dataset and an AE trainer. Part H turns a pre-trained AE into a
next-step time-stepper; the AE itself is **never** a forward model.

### 26. `TadpoleAE` — the wrapper architecture

[architectures/tadpole_ae.py](../libs/neural-surrogates/src/neural_surrogates/architectures/tadpole_ae.py)
wraps the **vendored** `TadpoleAutoencoder`
([architectures/_tadpole/](../libs/neural-surrogates/src/neural_surrogates/architectures/_tadpole/),
from [tum-pbs/Tadpole](https://github.com/tum-pbs/Tadpole)) behind this repo's
conventions. We do **not** touch our `P3D` wrapper or `p3d_surrogate` — the AE
uses Tadpole's own P3D encoder/decoder, which ship the KL/VAE head.

Only the autoencoder subtree is vendored (like `_upt/`), **not** an external
`tadpole` dependency: upstream's `requirements.txt` pulls in `torchfsm` (its
online data-generation dep, unused here) → `vape4d`, an unnecessary,
resolution-risky chain the AE path never imports. The vendored files are
byte-for-byte upstream except these documented pyurbanair edits: (1) the `GIFt`
import (upstream's integer-rank LoRA library, used only by a branch we never
take; we drive LoRA through PEFT) is made optional, (2) the optional
**geometry-branch projections** in `architecture/p3d/{conv,core,kl,skip_wrapper}.py`
and `model/{autoencoder,dft}.py` (each of those files' module docstrings states
its own injection points; they are created **only** when the caller passes
`geom_in_dims`, so on the default path nothing is added), and (3) three
value-preserving speed fixes: `PixelShuffle3d` builds its permutation without a
tensor round trip (`p3d/modules.py`; upstream's `arange(...).tolist()` is a
`torch.compile` graph break), `SequentialModel` keeps its positional table on
the device (`downstream/llm.py`; upstream re-copied it host->device, a CPU-GPU
sync, on every call), and `AttentionBlock` uses `F.scaled_dot_product_attention`
when `use_mask=False` (`downstream/llm.py`; avoids materialising the $O(N^2)$
attention matrix on large latent grids). Preserving the
exact subtree keeps every internal relative import valid **and** the
encoder/decoder `state_dict` keys identical, so the HF `thuerey-group/Tadpole`
weights still load strictly. Runtime deps
(`diffusers`/`timm`/`einops`) are the `neural_surrogates[tadpole]` extra, imported
lazily inside `TadpoleAE.__init__` so `import neural_surrogates` stays light.

What the wrapper adds:

| Concern | Behaviour |
|---|---|
| **Normalization** | `normalize=True` z-scores each state channel with buffered training stats (`set_normalization`, saved with the weights) — the same contract as `P3D`/`UPT`, so `train.py`'s `get_normalization_stats` path just works. Standardising *before* the autoencoder folds channels into the batch makes each folded **state** crop ~`N(0,1)`, matching Tadpole's pre-training statistics (this is what the HF warm start relies on). The geometry-block channels are fed **raw** (see below), so on those few auxiliary channels the HF encoder sees out-of-distribution inputs — acceptable: they carry a bounded, near-constant geometry cue (not primary flow statistics) that the encoder adapts to during continued pre-training. |
| **Geometry** | Input is masked (`state * geometry`, obstacles zeroed) like `P3D`. With `encode_geometry=True` the mask (`{0,1}`) and, if `sdf_features` is on, the SDF channels (`[-1,1]`) are appended **raw** (already bounded; a 0/1 mask has no mean/std to standardise) as **extra folded encoder channels**, and *reconstructed* — on purpose: recon loss on the state alone would let the encoder discard geometry from the latent, so making it reconstruct the geometry block is the supervision that forces geometry *into* the latent, which is what the plan-03 DFT attends over. On a single-geometry corpus this re-encodes a constant per snapshot (intended for the multi-geometry regime; use `encode_geometry=False` for state-only / single-geometry). |
| **SDF features** | `sdf_features` (`none`/`sdf`/`grad`/`both`) appends the clamped-SDF / gradient channels alongside the encoded mask; requires `encode_geometry=True` **or** a `geometry_branch` (in branch mode the same channels feed the branch instead of the encoder), and must match the dataset's mode + `sdf_clamp_cells` (`train_autoencoder.yaml` interpolates them from `dataset`). |
| **Geometry branch** | `geometry_branch: {width: 32}` (default `null`) switches geometry from *content* to *conditioning* — see below. |
| **Spatial processing** | `spatial_mode: local` preserves independent tiles; `global` processes each whole rectangular field; `halo` uses overlapping encoder/decoder tiles and keeps central cores. `encoder_crop_size` accepts a scalar or an anisotropic `[z, y, x]` shape; local/halo pad each axis to its tile size, while global pads only to stride 16. See below. |
| **Params** | Deliberately **not** an AE input — physical params condition dynamics, not single-snapshot appearance (they enter in plan 03). `n_params` is accepted for signature parity and ignored. |
| **Pretrained** | `pretrained`: `none` (random) / `hf` (`thuerey-group/Tadpole` weights for the size, via `huggingface_hub`) / `{encoder, decoder}` local paths. |

**Geometry branch (`geometry_branch`, off by default).** The alternative to
folding. `GeometryBranch`
([architectures/tadpole_geometry_branch.py](../libs/neural-surrogates/src/neural_surrogates/architectures/tadpole_geometry_branch.py))
is a small trainable conv net (strided conv → GroupNorm → GELU → conv per level)
that maps the raw geometry block `[mask, (sdf, ∇sdf)]` — on the **padded** grid —
to four feature maps at strides `(1, 2, 4, 16)` with widths
`(w, 2w, 4w, 8w)` by default. Those strides are exactly the resolutions the
vendored P3D stack exposes, and each level is added through a **zero-initialised
`1×1×1` `Conv3d`** at a matching point:

| Level (stride) | Encoder | Decoder |
|---|---|---|
| 0 (1) | after `feature_embed` | just before `decompress` (after the last upsampling) |
| 1 (2) | after `downsampling_layers[0]` | after `upsampling_layers[0]` |
| 2 (4) | after the last `downsampling_layers` | at the conv up-path's input |
| 3 (16 = latent grid) | — | the decoder's **latent input**, before the transformer decoder (`geom_latent_proj`) |

The projections live **inside** the vendored encoder/decoder, so they travel in
`encoder.pt` / `decoder.pt`; the branch itself is a separate module saved as
`geometry_branch.pt` (§29). In this mode geometry is **neither folded nor
reconstructed**: the working space is the state channels only
(`n_geometry_channels == 0`), there is no geometry recon term (the trainer's
`geom` term is identically zero, no config change needed), and latent capacity
stays on the flow — "condition, don't predict". `encode_geometry` must therefore
be `False`: setting both **raises** (they are mutually exclusive). `sdf_features`
stays available and feeds the branch.

Because every projection is zero-init, a freshly built branch-mode AE
reconstructs *exactly* what it would with the branch disconnected, so training
starts from the unconditioned AE. That also makes the warm start usable: with
`geometry_branch` set, `encoder.pt`/`decoder.pt` (or the HF weights) are loaded
**non-strictly**, and the load then fails loud unless the *only* missing keys are
the zero-init `geom_proj` / `geom_latent_proj` ones and nothing is unexpected —
so a genuinely mismatched checkpoint is still rejected.

> **First-step gotcha (harmless).** With a *randomly* initialised AE
> (`pretrained: none`), upstream zero-inits the transformer decoder's
> `final_layer.out_proj`, so at the very first optimizer step everything upstream
> of it — the encoder-side projections and the decoder's latent-input projection
> — receives exactly zero gradient. It resolves as soon as that layer moves; with
> a pretrained warm start it never occurs.

`forward(state, geometry, geom_features=None, *, return_kl_element=False,
working_space=False)`: by default returns the **physical-units** state
reconstruction `(B, C, *grid)` (obstacles zeroed) — the clean contract for plan
03 / notebooks. With `working_space=True` it returns `(recon, target)` of the
**full-channel working-space** reconstruction and its input target, which is what
the trainer needs to split the state / geometry loss without recomputing the
assembled input. `encode(...)` / `decode(...)` passthroughs are exposed for plan
03 and analysis. Sizes `S`/`B`/`L` (8.8M/38.1M/152.1M params; latent compression
16/8/4).

#### Spatial processing (AE and DFT)

Both wrappers expose the same architecture settings, saved with the model:

| Setting | Meaning |
|---|---|
| `spatial_mode: local` | Default and legacy behavior: encode/decode independent tiles. `encoder_crop_size` is either a scalar for cubic tiles or `[z, y, x]` for anisotropic tiles; every entry must be a multiple of 16. |
| `spatial_mode: local_blend` | AE only (the DFT rejects it). Exactly `local` for encoding, decoding, training (the `working_space=True` loss path, and train mode in general) and the state dict; only the eval-mode physical reconstruction of `TadpoleAE.forward` is additionally passed through the seam blend below (no gradient). |
| `spatial_mode: global` | Encode/decode each state channel over the whole rectangular domain. Pad each axis only to a multiple of 16; `encoder_crop_size` is unused. This uses more memory and retains the backbone's existing windowed attention. |
| `spatial_mode: halo` | Encode overlapping tiles with `halo_size` cells of context on each side, assemble the central latent cores, then decode overlapping latent neighborhoods and retain only central output cores. `encoder_crop_size` sets the per-axis core shape. |
| `halo_size` | Default 16; nonnegative multiple of 16, used only in halo mode. Zero gives tiles without overlap. Boundary halos are clipped at the padded domain edge. |
| `spatial_checkpoint` | DFT only, default `false`. Recompute every encoder/decoder tile call in backward (non-reentrant checkpoint) instead of keeping its activations. Same outputs and gradients; costs one more encoder and decoder forward. Training then keeps only each tile's latent core and skips, so with halo the activation memory scales with the tile size, not the domain. Without it, halo training keeps the activations of every tile (overlap included) and needs more memory than global. |
| `spatial_batch_tiles` | DFT only, default `false`. Stack tiles of equal shape into one encoder/decoder call (at most `max_internal_batchsize // (B*C)` tiles per call when that is set) instead of one call per tile. Same function up to batched-kernel rounding; removes the per-tile launch overhead that makes local/halo training many times slower than global. With `spatial_checkpoint`, `max_internal_batchsize` then also bounds the recompute memory. |

In **every DFT mode**, the latent time-stepping network runs **once over the
assembled full-domain latent grid**, joining all state variables. Halo mode
uses neighboring **evolved** latents during decoding, together with the
corresponding encoder skips and geometry features. It does not run independent
time-steppers on overlapping patches. Geometry folding and the separate branch
are supported in all three modes; geometry stays static.

**`local_blend`: shifted-tiling re-projection.** Independently decoded local
tiles leave seams on the tile grid. `TadpoleAE.blend_shifted_tilings(state,
geometry, geom_features=None, branch_features=None)` (what `local_blend` applies; callable on any
`local` / `local_blend` AE, `ValueError` otherwise) keeps the decoder in its
trained local mode and reconstructs the decoded field (tiling A) again on
tilings whose borders fall mid-tile of A. Every axis longer than its crop is
blended, including a z split into 16-cell slabs. For every non-empty subset of
the k tiled axes the shifted tiles are cut out of A's own padded working-space
input (the normalised, zero-padded field), `[c/2, padded − c/2)` along each
shifted axis, i.e. one tile fewer than A there, and encoded (posterior mode) +
decoded tile by tile (local, no halo). A geometry branch's features are sliced
from A's feature pyramid (`branch_features`, which `forward` and the generator
pass in; computed when not given) when every shift is a multiple of the latent stride
16, so a shifted tile sees exactly the conditioning A has at those cells; a
shift of 8 (crop 16) cannot be cut on the latent grid, so the branch is re-run
on the cut-out geometry block instead (its normalisation then sees that
sub-grid). A fold-mode AE reconstructs the state channels without the geometry
channels (folded channels are independent). A and the 2^k − 1 shifted
reconstructions are blended in physical space, on the cells each one covers,
with a separable partition of unity: per axis `sin^2(pi (i + 0.5) / c)` for A,
`1 −` that for the shifted tiling, and A alone wherever the nearest A border is
the domain edge. So only cells within half a crop of an interior seam of A
change; all others come back bit for bit (obstacles zeroed), and a single-tile
field is returned as given. This **reduces** seams rather than removing them:
the AE reproduces what it can represent, a seam in its input included, and
cells near the seams are reconstructed twice. Cost: 2^k − 1 extra AE encode +
decode passes, each over one tile fewer per shifted axis than A. `decode`
does not blend (it returns folded crops and has no geometry); the generator
applies it through its `local_blend` decode override (§36, measurements
there).

Halo processing trades extra computation for spatial context. It is a
finite-context approximation, not an exact reproduction of global processing:
normalization and attention depend on the region being processed. In particular,
larger halos should be evaluated on seam errors and rollout quality rather than
assumed equivalent to global processing. `max_internal_batchsize` limits the
encoder/decoder batch, not the full-grid latent transform or all saved training
activations; in local mode `encode(...)` honours it too.

Measured on the idealized data with `tadpole_ae_s_new` (trained `local`,
`[16, 32, 32]`), 2026-10 (details in the halo study report):

- The frozen AE is a function of its training tile, not of the field. AE
  reconstruction error (z-scored NRMSE, 60 val/test frames): local
  `[16,32,32]` 0.139 (its training mode), halo 16 / `[16,32,32]` 0.230,
  local `[16,64,64]` 0.248, global 0.288, larger halos 0.30–0.31. Per-tile
  GroupNorm statistics or per-tile latent attention do not recover it
  (diagnostic: < 0.001 change); every latent cell of a 32-wide tile touches
  the tile border, so the zero padding of the convolutions is part of what it
  learned. Seams: error jump across 32-cell tile borders vs interior is 1.29×
  for local, 1.56× for halo 16 (core 32), 1.0× for halo 32 and global.
- After 400 fine-tuning steps the modes are close (one-step NRMSE local 0.528,
  halo 16 0.507, halo 32 0.508, global 0.512): LoRA re-adapts the AE to its
  context quickly, so the starting error is not decisive.
- Halo computes every overlapped cell several times (tiles with 16-cell halos
  around 32-cell cores: 3.7× the cells of the domain in 2-D, 7.3× when z is
  tiled too) and pads the domain to a multiple of the core. Without
  `spatial_checkpoint` training keeps all of it (16×112×224: 12.2 GB vs 3.75 GB
  global); without `spatial_batch_tiles` the per-tile loop is ~20× slower than
  global. With both knobs halo trains, but `global` + `spatial_checkpoint` is
  cheaper on both counts (RTX 3090, S AE, horizon 4, 2 grad steps):
  32×144×192 global 0.38 s/it 7.3 GB, global+checkpoint 0.50 s/it 3.3 GB,
  halo 16 `[32,64,64]` batched+checkpoint 1.26 s/it 5.0 GB; 32×272×320
  (2.8 M cells) global 1.23 s/it 21.8 GB, global+checkpoint 1.37 s/it 10.1 GB,
  halo 16 `[32,64,64]` batched+checkpoint (`max_internal_batchsize: 6`)
  4.06 s/it 11.6 GB. Halo keeps every tile's skips (and gathered geometry
  features) with the overlap, so it does not bound training memory by itself.
  Do not tile z with a halo (use the full z as the core's z size).
- A model must be deployed in the spatial mode (and tile/halo sizes) it was
  trained in: the encoder/decoder compute different functions in each. The
  one exception is `local_blend`, which trains as `local`: a `local`-trained
  AE loads unchanged (same state dict) with `spatial_mode: local_blend`, and
  back.

For example, set these in `train_autoencoder.yaml` or `train_dft.yaml`:

```yaml
architecture:
  spatial_mode: halo  # local | local_blend (AE only) | global | halo
  encoder_crop_size: [16, 32, 32]  # (z, y, x); scalar 32 remains valid
  halo_size: 16
```

For a `16 × 64 × 64` field, `[16, 32, 32]` produces `1 × 2 × 2` tiles per
channel with no padding; scalar `32` would pad the z axis from 16 to 32.

AE and DFT may use different spatial modes without changing weight shapes or
re-pretraining the AE. Their geometry configuration must still agree. A DFT
starts from the AE reconstruction **under its selected processing mode**;
changing the mode can change that reconstruction. Old configs without these
keys retain local processing and the same state-dict keys.

### 27. `SnapshotDataset` — single time slices

[datasets/snapshot.py](../libs/neural-surrogates/src/neural_surrogates/datasets/snapshot.py)
is the representation-learning sibling of `TransitionDataset` (§6): it reads the
same on-disk split but every `(trajectory, t)` pair is a sample — a single state
snapshot, **no** next-step target and **no** params. It reuses the file
discovery, lazy `xr.open_dataset`, geometry-mask loading and content-deduped SDF
computation, and exposes empty `param_names` / zero-width `_params` so the shared
`get_normalization_stats` path (`training/data_utils.py`) works unchanged (its
param branch degenerates to empty stats). Items: `state` `(C, *grid)`, `geometry`
`(*grid,)`, optional `geom_features` `(C, *grid)`. `time_stride` sub-samples
snapshots to decorrelate them; `random_crop_size` returns a random spatial crop
per item (the paper's intermediate pre-cropping — more crop diversity, smaller
batches; default `null` = full field). `snapshot_collate` ships a shared
geometry once as `(1, *grid)` (the full-field fast path) and falls back to
stacking per-sample geometry when random-cropping. Each loader worker keeps
**one** trajectory's NetCDF file open: it is reused within a trajectory batch
and closed when the next batch switches trajectory. netCDF4 keeps a chunk cache
per open variable (64 MiB each for u/v/w on the realistic corpus), so keeping
every visited file open, as shuffled multi-geometry batches would, exhausts
worker RAM mid-epoch. Hence `cache: true` only keeps the current trajectory in
memory here, not the whole split.

### 28. `AutoencoderTrainer` — the (V)AE loss

[training/autoencoder.py](../libs/neural-surrogates/src/neural_surrogates/training/autoencoder.py)
reuses all of `BaseTraining`'s machinery (device/AMP, warmup+cosine LR, grad
clip, early stopping, checkpoint/resume, `metrics.csv`, best-weights) but has
**no** pushforward curriculum (a snapshot AE has no time axis). It overrides
`_forward` to compute

```
loss = masked_mse(state_recon, state)                       # fluid cells only
     + geometry_recon_weight * mse(geometry_recon, geometry_block)
     + kl_weight * kl_elem.mean()
```

on a `SnapshotDataset` batch. The state reconstruction MSE is fluid-masked
(obstacle cells carry no signal); the geometry/SDF channels (present only when
`encode_geometry`) get their own small weight so the total stays dominated by
state reconstruction; `kl_weight` (β) defaults tiny (latent-diffusion
convention). `kl_weight=0` + `latent_type="mode"` degrades to a plain
deterministic AE — the "AE core" of the staged scope, one config knob away. The
per-term breakdown (`recon` / `geom` / `kl`) lands in `metrics.csv` via
`_aux_terms`.

**Deterministic validation.** Under `latent_type: "sample"` the training loss
samples the latent (VAE-proper), but the trainer's validation path forces the AE
to use the **mode** latent (it temporarily sets `latent_type="mode"` for the
duration of `_validate`, restoring after). Validation loss is therefore
noise-free, so best-weights selection and patience-based early stopping ride on a
stable signal rather than sampling jitter — the val curve is reproducible across
runs at a fixed checkpoint.

### 28b. `TadpoleDiscriminator` — the optional adversarial (GAN) loss

MSE is minimised by the conditional **mean**, so a pure MSE+KL autoencoder blurs
away exactly the small-scale structure urban flow lives on (shear layers, wakes,
the sharp gradients hugging building faces). The VQGAN / latent-diffusion fix is
a **patch critic**: a small 3-D convolutional discriminator that scores local
patches of the reconstruction and adds an adversarial term rewarding texture the
pixel loss cannot see.
[architectures/tadpole_discriminator.py](../libs/neural-surrogates/src/neural_surrogates/architectures/tadpole_discriminator.py)
wraps the vendored `P3DDiscriminator` (a P3D encoder backbone + a `1x1x1` conv to
one channel, so it emits a logit **map** `(B, 1, d, h, w)`, downsampled by 16;
the paper's scalar "belief" is that map's mean). It is **off by default**
(`discriminator: null`) and the default path is byte-identical to the pure-VAE
loss above — no critic, no second optimizer, no extra `metrics.csv` columns.

**The critic is conditioned on geometry.** Its input is the AE's *working-space*
field with the geometry block concatenated as extra channels:
`n_input_channels = n_state_channels + (1 + n_sdf_feature_channels)`. Both the
real and the fake pass are given the **true** geometry block — never the
reconstructed one, which would let the AE hide flow errors behind a distorted
obstacle field. The trainer settles the channel contract once at construction and
fails loudly (naming both counts) on a mismatch; `train.py` (tasks.py) injects
`n_state_channels` / `encode_geometry` / `sdf_features` from the *built model*, so
the critic and the AE cannot disagree. Both real and reconstructed state
channels are zeroed inside solids before either critic pass; geometry/SDF
conditioning remains unmasked, and adversarial gradients act only on fluid
state cells.

> **Deliberate deviation from upstream — do not "fix" it back.** Tadpole
> (Appendix C.1) feeds its critic the same *folded, single-channel* crops the
> encoder sees (`(B, C, X, Y, Z) → (B*C, 1, 64³)`, `in_channels=1`), so its
> discriminator never sees state and geometry — or even two velocity components —
> together. We deliberately do **not** fold: obstacle-adjacent sharpness is the
> artefact an urban-flow AE gets wrong, and scoring each channel in isolation
> makes that structurally invisible. Everything else follows the paper.

Per training step (a standard 1:1 alternating update):

```
loss += coeff * hinge_g_loss(D(fake))            # generator side, in _loss
coeff = ramp * adv_weight * lambda
                                                 # then, after the AE's step:
d_loss = hinge_d_loss(D(real), D(fake))          # _after_optimizer_step, detached pair
```

| Knob | Default | What it does |
|---|---|---|
| `adv_weight` | `1.0e-4` | **Maximum** adversarial scale (paper: "a maximum scale value of 1e-4"). |
| `adv_start_step` | `1000` | Term is exactly zero and the critic is not updated before this **global optimizer step**. |
| `adv_ramp_steps` | `1000` | Linear ramp 0→1 over this many further steps (`0` = step on at full strength). |
| `adaptive_adv_weight` | `true` | Esser et al. (2021) gradient balancing: `lambda = ‖∂recon/∂w_out‖ / ‖∂adv/∂w_out‖`, clamped to `[0, 1]`, so the effective coefficient lives in `[0, adv_weight]` and needs no per-dataset tuning. Costs two `torch.autograd.grad` probes per step. |
| `disc_recon_threshold` | `null` | Optional upstream gate: update the critic only once the masked L2 recon is below this (upstream uses `1e-3`, tied to *their* normalisation — hence off here). Costs a host sync per step. |

Warm-up is counted in **optimizer steps, not epochs** — the paper specifies
iterations, and our snapshot corpora differ in size by more than an order of
magnitude, so an epoch is not a portable unit. The counter is persisted in
`checkpoint.pt`, so a resumed run continues the schedule rather than restarting
the warm-up; the critic, its optimizer and its `GradScaler` are persisted too, and
a checkpoint predating the extension still resumes (the keys are simply absent).
The adversarial term is **never** part of the validation loss: it would make the
val curve jump at the warm-up boundary and stop being a comparable yardstick for
best-weight selection. `adv` / `adv_w` / `d` join `metrics.csv` when the critic is
configured.

`BaseTraining` gained exactly one thing for this: a no-op
`_after_optimizer_step(batch)` hook called once per optimizer step, where the
critic takes its turn. Every other trainer is unaffected.

**AMP caveat.** The adaptive weight probes gradients on the *unscaled* losses,
which is exact under the default `amp_dtype: bfloat16` (where `GradScaler` is
constructed disabled). Under **fp16** loss scaling those probes could underflow
and collapse `lambda` to its fallback — set `adaptive_adv_weight: false` if you
must run the adversarial path under fp16.

### 29. Config + script + artifacts

`train.py --config-name surrogate/train_autoencoder`
([train_autoencoder.yaml](../configs/surrogate/train_autoencoder.yaml),
`task: autoencoder`): datasets → `TadpoleAE` with `n_state_channels` from the
data → `set_normalization` → optional discriminator (§28b) → save
`config.yaml` → `AutoencoderTrainer.fit()`. The architecture's `sdf_features`
/ `sdf_clamp_cells` interpolate the dataset's, so the two always agree; the
KL, geometry and adversarial weights are in `loss_weights`.

```bash
pixi run -e dev python scripts/surrogate/train.py --config-name surrogate/train_autoencoder \
    paths.data_dir=training_data/pylbm_barcelona name=tadpole_ae_s
```

Artifacts in `model_weights/<name>/`: `weights.pt` (full `TadpoleAE` state
dict), plus `encoder.pt` / `decoder.pt` via `save_separate_weights` (the
handoff to the DFT stepper and the latent generator), and `config.yaml` /
`checkpoint.pt` / `metrics.csv` as usual. In geometry-branch mode one more
file sits next to them — `geometry_branch.pt`, a plain `state_dict` of the
branch (the encoder/decoder projections it feeds already travel inside
`encoder.pt`/`decoder.pt`); `TadpoleTimeStepper` loads it (§31). These
exports are cut from `weights.pt` at the start of each run that already has
one, every time the trainer saves new best weights, and once more after training, so they always match
`weights.pt`, also when a job is killed at its time limit. Resubmitting the
same command resumes from `checkpoint.pt`; `num_epochs` is the total.

**Batching.** `training.yaml` ships the `TrajectoryBatchSampler` (§6), which
replaces `dataloader.batch_size` / `shuffle` / `drop_last` (set the batch size
on `batch_sampler`), draws every batch from one trajectory (needed for
multi-geometry corpora; `group_by: grid` mixes trajectories of one grid shape
instead, §6) and caps it at `max(1, cell_budget // cells)` cells:
on large grids that silently drops the batch to 1, so size `cell_budget`
from a known-good run (`batch_size * cells_per_sample`).
`train_autoencoder.yaml` sets `batch_size: 8`, `cell_budget: 393216` and
`random_crop_size: 64`. `cell_budget` counts each trajectory's **full** grid,
not the random crop the dataset returns, so it does not bound crop memory: for
crop training on large grids set `cell_budget: null` and tune `batch_size`
directly. Choose each `encoder_crop_size` entry as a multiple of
16 that divides the crop (or grid) along that axis: non-divisible axes are
zero-padded every forward, which wastes compute and inflates the logged `kl`.

**Pre-chunked data (optional).** Snapshot reads of a realistic corpus are
dominated by the NetCDF chunk layout the data was written with. With
`prechunk.output_root` set, `train.py` first writes (or validates) a lossless
re-chunked copy of every `state/<split>/sample_*.nc` there
([datasets/rechunk.py](../libs/neural-surrogates/src/neural_surrogates/datasets/rechunk.py):
time chunk 1, `prechunk.spatial_chunks` (`[16, 64, 64]` here) spatial chunks,
zlib level 1), then trains on it. It writes whole output chunks at a time:
filling a chunk piecemeal recompresses it on every write.
Only the physical storage changes: every split, frame, value, coordinate and
attribute is kept, packed values are copied as stored. A manifest of source and
output file fingerprints makes an interrupted preparation resume, and a changed
source or option fails rather than mixing data (pick a new directory to
rebuild); a lock stops two writers. A complete copy is validated without the
lock and without writing, so runs can share it and it may be read-only. The
lock is node-local on BeeGFS (`tuneUseGlobalFileLocks = false`): never let two
preparations of one directory run at once (submit training with
`--dependency` on the prep job). `config.yaml` keeps the source
`dataset.root_dir`, while the normalization stats are cached under the copy.
The `prechunk` block lives in `training.yaml` (whole frames,
`spatial_chunks: null`) and this config overrides it with tiles; `stepper`,
`finetune_stepper` (so the baselines too) and `dft` read whole frames, so one
whole-frame copy of a corpus serves all of them. They read their params from
`dataset.root_dir` (`TransitionDataset(param_root=...)`), and the steppers
stream their state normalization stats from the source, whose big chunks read
a whole split faster than the copy. The stats cache keys on the dataset family
(`TransitionDataset` / `SnapshotDataset`), so subclasses such as
`RolloutTransitionDataset` share their parent's cache.
`prechunk.max_buffer_mb` (default `1024` MiB, excluded from the manifest so
raising it never invalidates an existing copy) bounds the per-slab copy buffer;
raise it (e.g. `16384`) for large-chunk files so each source chunk is
decompressed once. `prechunk.prepare_only=true` makes the copy and exits without building a model,
so it can run as a CPU job before the GPU one
(`job_scripts/<machine>/surrogate_prechunk_data.slurm`, see
[job_scripts.md](job_scripts.md)).

### 30. File map

| Piece | File |
|---|---|
| `TadpoleAE` wrapper | [architectures/tadpole_ae.py](../libs/neural-surrogates/src/neural_surrogates/architectures/tadpole_ae.py) |
| `TadpoleDiscriminator` + GAN loss helpers | [architectures/tadpole_discriminator.py](../libs/neural-surrogates/src/neural_surrogates/architectures/tadpole_discriminator.py) |
| `GeometryBranch` | [architectures/tadpole_geometry_branch.py](../libs/neural-surrogates/src/neural_surrogates/architectures/tadpole_geometry_branch.py) |
| Vendored autoencoder subtree | [architectures/_tadpole/](../libs/neural-surrogates/src/neural_surrogates/architectures/_tadpole/) |
| `SnapshotDataset` / `snapshot_collate` | [datasets/snapshot.py](../libs/neural-surrogates/src/neural_surrogates/datasets/snapshot.py) |
| Lossless re-chunked copy (`prechunk`) | [datasets/rechunk.py](../libs/neural-surrogates/src/neural_surrogates/datasets/rechunk.py) |
| `AutoencoderTrainer` | [training/autoencoder.py](../libs/neural-surrogates/src/neural_surrogates/training/autoencoder.py) |
| Config | [configs/surrogate/train_autoencoder.yaml](../configs/surrogate/train_autoencoder.yaml) |
| Run script | [scripts/surrogate/train.py](../scripts/surrogate/train.py) (`task: autoencoder`) |
| Tests | [test_autoencoder_pretraining.py](../tests/neural_surrogates/test_autoencoder_pretraining.py), [test_tadpole_discriminator.py](../tests/neural_surrogates/test_tadpole_discriminator.py), [test_autoencoder_adversarial.py](../tests/neural_surrogates/test_autoencoder_adversarial.py), [test_tadpole_geometry_branch.py](../tests/neural_surrogates/test_tadpole_geometry_branch.py), [test_snapshot_rechunking.py](../tests/neural_surrogates/test_snapshot_rechunking.py) |

---

## Part H — Autoencoder → time-stepper (Tadpole DFT)

Turn a **pre-trained** autoencoder (Part G) into a next-step forward model
with Tadpole's **DFT** ("Dynamic Fine-Tuning") recipe: a *frozen* encoder/decoder
with **zero-initialised** reintroduced skip connections (the paper's γ scales) and
a **zero-initialised** latent sub-network that together act as a trainable
increment *around* the frozen AE reconstruction. This is plan 03 of the
[surrogate plans](plans/implemented/neural_surrogates/00_master_plan.md); it composes
plans 01 (LoRA/PEFT) and 02 (`TadpoleAE`, `encoder.pt`/`decoder.pt` handoff) — the
DFT stage is "just" a plan-01 fine-tune with a different architecture plus a few
extra fully-trained modules.

### 31. `TadpoleTimeStepper` — the wrapper architecture

[architectures/tadpole_stepper.py](../libs/neural-surrogates/src/neural_surrogates/architectures/tadpole_stepper.py)
adapts the **vendored** `TadpoleDFT`
([architectures/_tadpole/model/dft.py](../libs/neural-surrogates/src/neural_surrogates/architectures/_tadpole/model/dft.py))
to this repo's forward contract `forward(state, params, geometry,
geom_features=None) -> state_next` (what `Trainer._forward` and
`NeuralSurrogateForwardModel._rollout_chunk` call). Field IO (masking, per-channel
z-scoring, geometry+SDF channel assembly, crop-multiple padding, `set_normalization`)
is shared with `TadpoleAE` through the
[`_TadpoleFieldIO`](../libs/neural-surrogates/src/neural_surrogates/architectures/_tadpole_field_io.py)
mixin, so the two wrappers behave identically on the plumbing.

What the wrapper adds around `TadpoleDFT`:

| Concern | Behaviour |
|---|---|
| **Frozen enc/dec + LoRA** | Built with `encoder_ft_state="frozen"` / `decoder_ft_state="frozen"`; the pre-trained `encoder.pt`/`decoder.pt` are loaded via the DFT's own `weight_encoder`/`weight_decoder` **load-before-skip-wrap** path (so keys line up with the raw `_KLP3DEncoder`/`_P3DDecoder`). LoRA is injected **externally** through plan 01's PEFT stack (not Tadpole's bundled GIFt path), so `lora.variant` and the merged-`weights.pt` export work here too. |
| **Latent sub-network** | `subnetwork="default"` builds a `ParamConditionedSubnetwork` wrapping a vendored `SequentialModel` (`attention_method="naive"` — the dev box has **no** triton, so the upstream `"hyper"` attention is unavailable) over the folded latent tokens, with `init_zero_proj=True` so its output is exactly `0` at init. `None` builds no sub-network (pure frozen AE). |
| **Param conditioning** (our addition; Tadpole has none) | `param_conditioning="film"` (default): the (z-scored) params `(B, P)` drive a small MLP with a **zero-initialised** output layer producing per-channel `(scale, shift)` applied to the latent tokens as `x*(1+scale)+shift`. `"token"`: an additive (adaLN-style) zero-init param embedding. `"none"` or `n_params==0`: **no** conditioning module at all (repo no-op rule) — the module tree is byte-identical to a param-free build. |
| **Normalization** | State stats are **inherited** from the AE (read from `<ae_dir>/weights.pt`) so the frozen encoder sees its pre-training distribution; `set_normalization` installs the fine-tune split's **param** stats (used to z-score params before conditioning). Buffers travel with the checkpoint. **Fail-loud:** if the AE dir's `weights.pt` is missing or lacks `state_mean`/`state_std`, loading the stats now **raises** (repo convention) rather than silently continuing with identity zeros/ones — the only exception is an explicit `recompute_normalization` opt-out, which will overwrite the stats anyway. |
| **Geometry** | Masked like `P3D` (`state * geometry`); with `encode_geometry=True` the mask (+SDF) channels ride through the frozen encoder exactly as in pre-training, so the latent tokens the sub-network attends over carry geometry. Output geometry channels are discarded (geometry is static). Must match the AE. |
| **Geometry branch** | `geometry_branch: {width: 32}` (default `null`): the AE's pre-trained branch is reused, **frozen**, and its features condition the frozen enc/dec and the latent sub-network — see below. Mutually exclusive with `encode_geometry`; must match the AE. |

**Optional state mixing on DFT skips.** Set
`architecture.skip_mixing: {width: 32, levels: [4, 8]}` to add one pointwise
bottleneck adapter at each selected spatial stride (`1`, `2`, `4`, `8`). The
adapter concatenates aligned state-variable features, applies per-voxel
LayerNorm, a `1×1×1` projection to `width`, GELU, and a zero-initialized `1×1×1`
projection back to the original feature count. Its correction is split by state
and added as `decoder + gamma * skip + mixer(all_state_skips)`. It bypasses the
zero-initialized gamma so its output projection receives gradients immediately;
only the final projection starts at zero. Geometry channels are excluded, though
geometry-branch conditioning already present in state features is retained.

The default `null` creates no adapters and preserves the original execution and
checkpoint keys. Enabling mixing requires no AE retraining; adapters train fully
through the `skip_mixing` entry in `trainable_modules`, and are saved in merged
`weights.pt` with their architecture config. Start with strides `[4, 8]`; adding
`[1, 2]` increases activation memory and compute. All three spatial modes are
supported. States are gathered per region before mixing, independent of the
encoder/decoder batch chunk limit. With mixing enabled, local mode also uses
`encode`/`decode`'s full-grid latent plus `SpatialResiduals` contract (otherwise
local mode retains its original crop-folded contract). No extra spatial halo is
needed for these pointwise adapters.

**Subnetwork controls.** `architecture.subnetwork_cfg` exposes overrides for
the latent transformer (for example `use_checkpoint: true`, `n_layers`,
`hidden_size`, `num_heads`, and `film_hidden`). Its defaults retain full-domain
attention. `use_checkpoint` recomputes transformer activations during backward
to reduce memory. Positive `in_context_patches` selects overlapping windows of
flattened spatial tokens and averages their predictions back onto every token;
this changes the attention context and should be evaluated separately from the
default global model.

**Geometry branch.** With `geometry_branch={...}` the stepper reuses the AE's
branch instead of folding geometry: it builds `GeometryBranch(in_channels=1 +
n_sdf, **geometry_branch)`, loads `<pretrained_ae_dir>/geometry_branch.pt` (a
plain `state_dict`; **fail loud** if absent, since a random branch would feed the
frozen AE conditioning it has never seen) and **freezes** it — the branch is part
of the frozen AE, exactly like `encoder.pt`/`decoder.pt`, and `train_dft.yaml`'s
`trainable_modules` never lists it. `skip_pretrained_load` (the deploy
build) is the only sanctioned way past the load, because the merged
`weights.pt` already carries the branch as a submodule. The four features are
injected in two places:

* **enc/dec projections** — the same zero-init `1×1×1` convs as in the AE (§26),
  which arrive already trained inside `encoder.pt`/`decoder.pt`; the folded
  feature pyramid is chunked alongside `x` when `max_internal_batchsize` bites;
* **spatial FiLM on the latent sub-network** — `ParamConditionedSubnetwork`
  gains a zero-init `Conv3d(out_dims[3], 2 * in_dim, 1)` (`geom_cond_dim > 0`;
  `0` builds nothing) that maps the *unfolded* level-3 feature, on the latent
  grid, to a **per-token** `(scale, shift)` applied as `x * (1 + scale) + shift`
  after the existing param FiLM. The stepper checks that this feature's grid is
  the padded grid / 16 before handing it over.

The enc/dec projections are frozen along with the encoder/decoder they live in
(and the `tadpole_encdec` LoRA preset skips them — they are `1×1×1` convs), so
during DFT fine-tuning the **only trainable geometry path is the FiLM**.

Only the **state** crops are folded in branch mode (`n_geometry_channels == 0`),
so the sub-network already reads and writes `C * Cl` channels and only state
crops are decoded — "condition, don't predict". `encode_geometry` must be
`False`; setting both raises.

**Residual convention.** Output is `state_next = dft_state * mask` — the DFT
*directly* predicts the next state (it morphs its own reconstruction toward
`u_{t+Δt}`); there is **no** separate `state + increment` term. `predict_residual`
is kept for API parity but is a no-op framing here (`state + (dft_state - state) ==
dft_state`). The trainable increment is *intrinsic*: the zero-init sub-network / γ
skips are the learned morph around the frozen AE reconstruction.

**Identity-at-init invariant.** At construction the sub-network output is `0`
(`init_zero_proj`), the γ skip `scales` are `0` and `latent_residual_scale == 1.0`,
so the DFT output is **identical to the plain-AE reconstruction** of the same
working-space input. `stepper._ae_reference_recon(state, geometry)` exposes that
pure-AE reconstruction cheaply (same encode/decode with the sub-network bypassed
and skip residuals zeroed), and the unit test asserts `stepper(state) ==
stepper._ae_reference_recon(state, geometry)` **exactly** (0.0 in practice) — the
single most informative test of the DFT wiring (it proves every zero-init and the
skip gating are correct). This holds in branch mode too: the enc/dec projections
belong to the frozen AE, so `_ae_reference_recon` applies the *same* branch
features, and the only new DFT-side addition — the spatial FiLM — is zero-init. This is *not* `state_next == state`: that holds only for
a perfectly-reconstructing AE, a **training** outcome, not a wiring invariant.

### 32. Training path — `task: dft`

`train.py --config-name surrogate/train_dft`
([train_dft.yaml](../configs/surrogate/train_dft.yaml), `_dft` in
[tasks.py](../scripts/utils/tasks.py)). `pretrained_dir` is the **AE** export,
and the architecture is declared inline (`TadpoleTimeStepper` with
`pretrained_ae_dir: ${pretrained_dir}`, `size`, `spatial_mode`,
`param_conditioning`, `latent_type`, `subnetwork`, `skip_mixing`,
geometry settings). The task:

1. takes the AE's dataset `state_vars` / `sdf_features` / `sdf_clamp_cells`
   (and `param_vars`, `num_history_steps` = 1 unless set) for the fine-tune
   `TransitionDataset`s;
2. builds the stepper with `require_ae_state_stats = not
   recompute_normalization`: by default the AE's state stats are kept and only
   the param stats of the fine-tune split are installed (computed from the
   in-memory param tables; the state stats are not streamed);
3. freezes everything, injects LoRA on `dft.encoder` / `dft.decoder` with the
   `lora:` block (`target_preset: tadpole_encdec`), and unfreezes the
   `trainable_modules` (the NEW modules trained *fully*: `subnetwork`,
   `latent_residual_scale`, `skip_mixing`, the γ skip `scales`).
   `lora.fused_forward: true` is the fast path for this task: rank 32 is as
   wide as most S-size conv layers (32 channels; LoRA alone costs ~1.5× the
   frozen forward FLOPs, 32× on the 32→1 `decompress`), so one conv with the
   merged weight beats the low-rank branch. RTX 3090, bf16, horizon 4 / 2 grad
   steps: 0.538 → 0.344 s/it and 7.7 → 5.3 GB at 32×144×192, 0.309 → 0.242 s/it
   and 3.75 → 2.65 GB at 16×112×224;
4. stamps `skip_pretrained_load: true` / `pretrained_ae_dir: null` on the
   saved architecture and trains with `weights_transform=merge_to_state_dict`
   and the plan-01 export (§23 step 4).

The stepper's geometry settings (`encode_geometry`, `sdf_features`,
`geometry_branch`, `size`, `normalize`) must match the AE's: nothing
cross-checks them beyond the strict encoder/decoder weight load.

**Pre-chunked data (optional).** The `prechunk` block of `training.yaml`
(§29), whole frames (`spatial_chunks: null`): one chunk per frame and variable,
since every sample reads two whole domains (`t` and `t+K`). Give it its own
`output_root`; the autoencoder's crop-sized tiles make each whole-frame read
many small ones. The copy holds only `state/`, so the task reads the params
from `dataset.root_dir` (`TransitionDataset(param_root=...)`). On the realistic
uDALES corpus (BeeGFS, 40-frame source chunks) a frame read measured ~1.4 s
(decompression-bound) from the source, ~2.5 s (latency-bound) from the
autoencoder's copy and ~0.55 s with ~0.1 s CPU from whole-frame chunks, at
about the source's size.

```bash
pixi run -e dev python scripts/surrogate/train.py --config-name surrogate/train_dft \
    pretrained_dir=model_weights/tadpole_ae_s name=dft_s
```

**`tadpole_encdec` LoRA preset** ([targets.py](../libs/neural-surrogates/src/neural_surrogates/finetuning/targets.py)):
a regex selecting the Linear + 3×3×3 Conv3d leaves inside `dft.encoder`/
`dft.decoder` (`qkv`, `mlp.fc1/.fc2`, the outer adaLN, and the encoder/decoder
convs). The 1×1×1 convs (`to_latent`, `linear_conv`) and the `cpb_mlp`
positional-bias net are excluded for the same merge-safety / dead-capacity reasons
as the P3D presets.

### 32b. Fine-tuning a trained DFT — `finetune_dft.yaml`

`train.py --config-name surrogate/finetune_dft`
([finetune_dft.yaml](../configs/surrogate/finetune_dft.yaml)) adapts an
already-trained DFT (a §32 export, e.g. `dft_b`) to new data. It is the
`finetune_stepper` task (§23) with a DFT `pretrained_dir`: the architecture,
the merged `weights.pt` and the normalization buffers come from the DFT, whose
saved architecture already has `skip_pretrained_load: true`, so no autoencoder
dir is read. The task then freezes everything, injects fresh LoRA on
`dft.encoder` / `dft.decoder` and the latent subnetwork
(`lora.target_preset: tadpole_encdec+subnetwork`, below) and trains
`trainable_modules` fully. The export is §33's: `weights.pt` merges the new
adapters into the DFT and loads into a fresh stepper from `config.yaml`.

| Knob | Default | Meaning |
|---|---|---|
| `pretrained_dir` | `${paths.weights_dir}/dft_b` | the trained DFT (not the autoencoder) |
| `architecture.*` | all `null` (inherit) | optional runtime/memory overrides (`max_internal_batchsize`, `spatial_checkpoint`, `spatial_batch_tiles`, `subnetwork_cfg.use_checkpoint`) merged onto the pretrained model's `architecture`; `null` inherits unchanged (to lift a non-null pretrained `max_internal_batchsize` cap, pass a large int such as `9999`) |
| `paths.data_dir` | `${paths.training_data_dir}/pyudales_barcelona_finetune` | the new data (`dataset.root_dir`) |
| `lora.*` | rank 32, alpha 64, `tadpole_encdec+subnetwork`, `fused_forward: true` | adapters on the AE encoder/decoder and the subnetwork's transformer (`tadpole_encdec`: encoder/decoder only) |
| `trainable_modules` | `skip_mixing`, `dft.decoder.{conv,transformer}_decoder.scales`, `latent_residual_scale` | trained fully: the skip and mixer connections |
| `recompute_normalization` | `false` | keep the DFT's stats (its frozen encoder and subnetwork were trained with them) |
| `dataset.pushforward_steps` | 5 | final rollout horizon |
| `trainer.pushforward_start_steps` / `pushforward_epochs_per_step` | 3 / 3 | curriculum: horizon 3, 4, 5 |
| `trainer.grad_unroll_steps` | `${dataset.pushforward_steps}` | ≥ the horizon: backprop through every step |
| `trainer.activation_checkpoint_modules` | the conv blocks | memory, see below |
| `trainer.compile_modules` | the conv stems | as the `dft_b` run |
| `batch_sampler.batch_size` / `trainer.grad_accum_samples` | 1 / 8 | one sample per micro-batch, a step per 8 samples |
| `optimizer.lr` | `1e-4` | per-step warmup over epoch 0, then cosine |

**Skip and mixer connections.** The modules that carry the encoder features
past the latent bottleneck: `skip_mixing` (the zero-init pointwise state
mixers on the skips, §31; 77 k parameters at size B), the γ gates of the
encoder→decoder skips (`dft.decoder.conv_decoder.scales`,
`dft.decoder.transformer_decoder.scales`, 2 + 2 scalars) and
`latent_residual_scale` (the gate of the latent residual around the
subnetwork, 1 scalar). Frozen: the base weights under the adapters, the
subnetwork's param FiLM (`param_mlp`) and geometry FiLM (`geom_film`), and
the `geometry_branch`; list e.g. `subnetwork.param_mlp` to train the param
FiLM fully. At size B (`dft_b`, 46.6 M base parameters) this trains 4.57 M:
3.67 M encoder/decoder LoRA, 0.82 M subnetwork LoRA (of its 4.7 M), 77 k
skip mixing and 5 gates. Entries that match nothing are skipped silently, so
check the `parameters trained` line `train.py` prints.

**Subnetwork LoRA presets** ([targets.py](../libs/neural-surrogates/src/neural_surrogates/finetuning/targets.py)):
`tadpole_subnetwork` selects the subnetwork transformer's Linears
(`seqmodel.input_proj` / `out_proj`, each layer's `attn.qkv` / `attn.proj` and
`mlp.{gate,up,down}_proj`); `tadpole_encdec+subnetwork` is the union with
`tadpole_encdec` (unchanged, what `train_dft.yaml` uses). The conditioning
heads are left out: `geom_film` is a 1×1×1 conv (not mergeable, §21) and
`param_mlp`'s first Linear has only P (3) inputs, fewer than the rank, so a
LoRA there is no low-rank update.

**Full backpropagation through the rollout.** The trainer runs the first
`K - g` steps of a horizon-`K` rollout under `no_grad`, with
`g = min(grad_unroll_steps, K)` (`BaseTraining._forward` in
[training/base.py](../libs/neural-surrogates/src/neural_surrogates/training/base.py)), so `grad_unroll_steps` ≥ the final
horizon gives `g = K` at every curriculum stage. Gradients still pass through
the frozen modules of earlier steps to reach their adapters.

**Memory (estimated, not measured).** Every grad step keeps its activations,
encoder and decoder ~98 % of them, the subnetwork < 1 % (so its adapters
cost no noticeable memory); freezing modules saves only their weight
gradients and optimizer state. From the H100 model of the B DFT (fused LoRA + compile:
≈ 0.5 GB + 8.9 GB per Mcell and sample for 2 grad steps,
[dft_training_speed_handover.md](plans/dft_training_speed_handover.md)), 5
grad steps take ≈ 22 GB per Mcell and sample: ≈ 36 GB for one 32×224×224
sample (1.6 Mcell), ≈ 30 GB with the default conv-block checkpointing (−18 %,
~−10 % samples/s), ≈ 20 GB checkpointing all four stages
(`[dft.encoder.conv_encoder, dft.encoder.transformer_encoder,
dft.decoder.transformer_decoder, dft.decoder.conv_decoder]`, about −65 %,
+30–50 % step time). Hence one sample per micro-batch: two fit an 80 GB A100
with conv-block checkpointing (≈ 60 GB), a 40 GB A100 takes one. Not the vendored
skip wrappers' `use_checkpoint` (reentrant: drops the encoder LoRA gradients,
see the handover).

**Measured** (`dft_b` on pyudales_barcelona_finetune, one DelftBlue A100 80 GB
PCIe, horizon 5, conv-block checkpointing, batch 1): 28.7 GB peak (nvidia-smi),
1.14 s per sample at 98 % device busy, so ~44 min per 2300-sample epoch at the
final horizon. The first step spends ~2.5 min compiling.

```bash
pixi run -e dev python scripts/surrogate/train.py --config-name surrogate/finetune_dft \
    pretrained_dir=model_weights/dft_b name=dft_b_ft_barcelona \
    paths.data_dir=training_data/pyudales_barcelona_finetune \
    prechunk.output_root=<whole-frame copy>
```

On the clusters: `job_scripts/{delftblue,snellius}/surrogate_finetune_dft.slurm`
(these defaults; `prechunk.output_root` as for §32, resubmit to resume).

### 33. ESMDA deploy + artifact layout

The export is the standard plan-01 shape, so
[§12](#12-neuralsurrogateforwardmodel) works with **zero** loader changes:

```
model_weights/<name>/
  config.yaml   # inline TadpoleTimeStepper arch (skip_pretrained_load: true,
                #   pretrained_ae_dir: null) + fine-tune dataset + pretrained_dir
  weights.pt    # full MERGED plain state dict (enc/dec + subnetwork + γ + LoRA)
  adapter/      # PEFT adapter (adapter_model.safetensors + adapter_config.json)
  checkpoint.pt, metrics.csv, best_val.json
```

`weights.pt` is the **sole source of truth** for this mode. Unlike a pure-LoRA
next-step fine-tune, the fully-trained NEW modules (`subnetwork`, the γ skip
`scales`, `latent_residual_scale`, and optional `skip_mixing`) live **only** in the merged `weights.pt`, not in
`adapter/` — which holds just the encoder/decoder LoRA deltas. So `adapter/` alone
cannot reconstruct the trained model here; it is **provenance-only** (a portable
record of the LoRA half). When a resumed run does not restore its best weights
(§22), `weights.pt` is the trainer's on-disk best while `adapter/` is the last
epoch's — the two can disagree, and `weights.pt` (what deployment loads) is the
one to trust.

The critical detail: the saved `architecture` node is stamped with
**`skip_pretrained_load: true`** and **`pretrained_ae_dir: null`**, so at deploy
time the stepper is rebuilt with random enc/dec (no AE dir needed) and the merged
`weights.pt` — which already contains every weight — overwrites them. Deployment
therefore never depends on the original AE dir still existing. Fixed-grid like
P3D (no `domain_flexible`); the ensemble `clone_for_member` shallow-share is
unaffected. Deterministic rollouts use `latent_type="mode"` (the default).

### 34. File map

| Piece | File |
|---|---|
| `TadpoleTimeStepper` / `ParamConditionedSubnetwork` | [architectures/tadpole_stepper.py](../libs/neural-surrogates/src/neural_surrogates/architectures/tadpole_stepper.py) |
| Vendored `TadpoleDFT` + downstream sub-network | [architectures/_tadpole/model/dft.py](../libs/neural-surrogates/src/neural_surrogates/architectures/_tadpole/model/dft.py), [.../architecture/downstream/](../libs/neural-surrogates/src/neural_surrogates/architectures/_tadpole/architecture/downstream/) |
| Shared field IO mixin | [architectures/_tadpole_field_io.py](../libs/neural-surrogates/src/neural_surrogates/architectures/_tadpole_field_io.py) |
| `tadpole_encdec` / `tadpole_subnetwork` / `tadpole_encdec+subnetwork` LoRA presets | [finetuning/targets.py](../libs/neural-surrogates/src/neural_surrogates/finetuning/targets.py) |
| Config | [configs/surrogate/train_dft.yaml](../configs/surrogate/train_dft.yaml), [finetune_dft.yaml](../configs/surrogate/finetune_dft.yaml) (§32b) |
| Run script | [scripts/surrogate/train.py](../scripts/surrogate/train.py) (`task: dft`; §32b: `finetune_stepper`) |
| `GeometryBranch` (shared with the AE) | [architectures/tadpole_geometry_branch.py](../libs/neural-surrogates/src/neural_surrogates/architectures/tadpole_geometry_branch.py) |
| Tests | [test_ae_to_timestepper.py](../tests/neural_surrogates/test_ae_to_timestepper.py), [test_tadpole_stepper_geometry_branch.py](../tests/neural_surrogates/test_tadpole_stepper_geometry_branch.py), `test_finetune_dft_*` and `test_continue_dft_*` in [tests/scripts/test_surrogate.py](../tests/scripts/test_surrogate.py) |

---

## Part I — Generative spin-up (latent flow matching, plan 07)

Replace the CFD spin-up with a **sample**: a conditional flow-matching model
trained in the latent space of a *frozen* pre-trained `TadpoleAE` (Part G)
generates a statistically developed flow state from the obstacle geometry and a
short history of the inflow parameters, and the surrogate rollout (Part D / H)
starts from it. This is plan 07 of the
[surrogate plans](plans/implemented/neural_surrogates/00_master_plan.md)
([07_latent_flow_matching_spinup.md](plans/implemented/neural_surrogates/07_latent_flow_matching_spinup.md));
it depends on plan 02 (the AE) and, for deployment, on the `TadpoleTimeStepper`
of plan 03. None of the DFT machinery (skips, gates, LoRA, skip mixers) is
involved — a generated latent has no input state whose encoder skips could be
reused, so decoding goes through the plain AE decoder.

The key deployment property (§40): with `spinup_source: generative` the initial
state is **regenerated on every cold forward call from each member's current
parameters**, so during the first ESMDA window every iteration and the final
posterior forecast re-condition the initial state on the *updated* parameters —
the LES cold-start lifecycle, without the LES. Flow time `tau` is an artificial
integration coordinate in `[0, 1]`; it has nothing to do with physical time or
the parameter-history cadence.

### 35. `SnapshotHistoryDataset` — snapshots plus their parameter history

[datasets/snapshot_history.py](../libs/neural-surrogates/src/neural_surrogates/datasets/snapshot_history.py)
subclasses `SnapshotDataset` (§27) — same file discovery, lazy I/O, geometry /
SDF handling, `sample_index`, `grid_shape` and geometry dedup — and adds the
physical conditioning a conditional generator needs. Every item carries, next
to `state` `(C, *grid)`, `geometry` `(*grid,)` and the optional `geom_features`,
a `params_hist` tensor `(Hp, P)`: the parameter rows at the saved times
`t-Hp+1 … t`, **oldest first**, ending at the snapshot's own time, columns in
the given `param_vars` order. Scalar (static) parameters are broadcast across
the history.

Two constructor arguments are **required** (`None` raises): `param_vars` — the
*ordered* conditioning schema, which the generator artifact records so
deployment can never substitute a different convention — and
`param_history_steps` (`Hp >= 1`). `random_crop_size` must stay `None`
(`NotImplementedError` otherwise): plan 07 v1 trains on full snapshots, since a
global latent generator trained on relocated crops needs its own assessment
(§41). Because the conditioning is physical, the dataset is strict where the
transition datasets are lenient:

| Contract | Behaviour |
|---|---|
| **Pairing** | State and parameter files are paired by sample id (the `sample_XXXX` stem), never by sorted position. A state sample without a param partner, or a param sample without a state partner, raises. |
| **Time coordinates** | Both files must carry a `time` coordinate (no alignment by index); the two must agree per sample (`allclose`), be finite and strictly increasing. Parameter values must be finite and the resolved variable set identical across samples. |
| **Cadence** | The median saved `dt` over every trajectory is stored as `history_dt_seconds`; every `dt` must lie within `cadence_rtol` (class default `0.05`, `0.1` in the config) of it, else the error names the sample and the step. Real corpora are slightly non-uniform (`pyudales_idealized` saves at 0, 4.85, 9.92, 15.00, … s), so an exact check would reject valid data while a loose one would let a mixed-cadence corpus train a generator whose `Hp` rows span an ill-defined duration. `Hp` samples span `(Hp-1) * history_dt_seconds` (12 × 5 s → 55 s). |
| **Anchors** | Anchors start at `t = Hp-1` so every history is fully recorded; a trajectory shorter than `Hp` raises. With `constant_prehistory=True` anchors start at `t = 0` and the missing leading rows repeat the first recorded row — valid **only** when the forcing was constant at those values before the first saved time (e.g. a constant-forcing spin-up at least `(Hp-1) * history_dt_seconds` long ending at the first save). Nothing verifies this against the corpus; the flag lives in the training config so the choice is explicit. `time_stride` thins the *anchors* only; histories always use contiguous saved steps. |
| **Shared reader** | The `(T, P)` per-trajectory parameter table is read by `load_param_table(param_path, t_len, param_vars, dtype) -> (Tensor, names)` in [datasets/_params.py](../libs/neural-surrogates/src/neural_surrogates/datasets/_params.py), hoisted from `TransitionDataset._load_params` (which is now a thin wrapper — same broadcasting of scalars, same length check, same error messages; behaviour unchanged and tested). |

The per-trajectory `_params` tables are kept exactly as `TransitionDataset`
keeps them, so `get_normalization_stats` (`training/data_utils.py`) yields
parameter mean/std over all saved times unchanged, and the inherited
`sample_index` / geometry dedup let `TrajectoryBatchSampler` (§6) bucket a
multi-geometry split as before. `snapshot_history_collate` delegates to
`snapshot_collate`: a shared geometry (+ SDF) ships once as `(1, *grid)`, a
batch mixing geometries (`group_by: grid`, §6) stacks them as `(B, *grid)`,
and `params_hist` goes through the default collate to `(B, Hp, P)`. On the trainer
side, `BaseTraining._prepare_snapshot_batch(batch) -> (state, geometry,
features)` — device upload plus the cached shared-geometry broadcast — was
hoisted out of `AutoencoderTrainer._prepare_ae_batch` (kept as a wrapper) so the
AE and the generator trainers share one implementation.

### 36. `TadpoleLatentGenerator` — the generator architecture

[architectures/tadpole_latent_flow.py](../libs/neural-surrogates/src/neural_surrogates/architectures/tadpole_latent_flow.py)
is a plain `nn.Module` (not a `_TadpoleFieldIO` mixin user — it delegates field
I/O to the AE it owns) with three parts: a **frozen** nested `TadpoleAE`
(`self.ae`), a flow-matching **velocity network** (a `ParamConditionedSubnetwork`,
§31, or an adaLN-Zero `AdaLNVelocityNet`, below) and the **normalisation buffers** (`latent_mean` / `latent_std` /
`latent_stats_installed`, `param_mean` / `param_std`).

**Frozen AE.** Exactly one of `pretrained_ae_dir` (training: the AE export's
`config.yaml` `architecture` node supplies the kwargs, its `weights.pt` is loaded
**strictly**) or `ae_kwargs` (deployment: the resolved kwargs saved with the
generator) must be given. Hydra keys are dropped, unknown keys fail loud, the
export's `dataset.state_vars` count must equal `n_state_channels`, and three
kwargs are pinned so the stored kwargs rebuild the very same AE anywhere:
`n_state_channels`, `pretrained: "none"` (no HF download at deploy) and
`latent_type: "mode"` (deterministic latents, plan 07 v1; the export's own
latent type is kept as `ae_export_latent_type` for the record — pinned on both
the wrapper and the vendored `ae.ae`, which read it independently). Every AE
parameter gets `requires_grad=False`, and the generator's `train(mode)` override
keeps the AE in `eval()` after `BaseTraining` calls `model.train()`. The AE
**must** have a geometry path — `encode_geometry=True` (folded geometry latents)
or a `geometry_branch` — else construction raises: there would be nothing to
condition on. Its `spatial_mode` / `encoder_crop_size` / `halo_size` are
inherited (recorded in `ae_kwargs`); they fix the latent grid, and only the
decoder's spatial policy can be overridden at sampling time (below). The
sha256 of the export's `weights.pt` is stored as `ae_fingerprint`.

**One canonical full-grid latent for all spatial modes.** The velocity network
always sees a single `(B, D, Zl, Yl, Xl)` token grid with `D = C * Cl` (`Cl` =
the AE's latent feature count per folded channel — 256 / 512 / 1024 for S / B /
L — read off `ae.ae.decoder.latent_size`), whatever the AE's spatial mode:

1. the AE's own helpers assemble the masked, z-scored working input and pad it
   with the inherited policy (`global` → stride 16, `local` / `halo` → the crop
   size);
2. `encode_spatial` (the shared `_tadpole_spatial` helper) runs the plain AE
   encoder for **every** mode and gathers one latent per central latent cell —
   local regions simply have a zero halo, so local mode produces exactly the
   latents the AE's own crop fold would, assembled on the full grid instead of
   left folded (tested exactly against the AE path);
3. the `(B*C, Cl, …)` result is reshaped to `(B, C*Cl, …)` and z-scored per
   latent channel with the buffered statistics.

Geometry enters as **conditioning only**, through the sub-network's spatial
FiLM, and is never generated. `_geometry_conditioning` is the single code path
both `encode_latents` and `geometry_condition` go through, so the state-free
conditioning at sampling time is bit-identical to the one seen in training:

| AE geometry path | `geom_cond` (spatial FiLM input, `G` channels) | What the decoder gets |
|---|---|---|
| **Fold** (`encode_geometry: true`) | the geometry block's deterministic latents, encoded separately from the state channels and z-scored with their own buffered stats (`G = D_geom = n_geometry_channels * Cl`) | the **raw** geometry latents re-appended after the denormalised state latents, in working-channel order (state, then geometry) |
| **Branch** (`geometry_branch`) | the branch's stride-16 feature (`feats[3]`, `G = branch.out_dims[3]`) | the full feature pyramid, expanded to the `(B*C, F, …)` full-grid layout `decode_spatial` slices regions from (`_full_grid_feats` — **not** the local `_fold_geom_feats` crop layout) |

`encode_latents(state, geometry, geom_features=None)` returns a
`LatentEncoding` dataclass (`z`, `geom_cond`, `decoder_geom_feats`,
`orig_shape`, `geom_latents`, `mask`); `geometry_condition(geometry,
geom_features=None, batch_size=None, dtype=None, device=None)` returns the same
with `z=None` (a single mask is expanded to `batch_size`);
`decode_latents(z, cond)` checks `z` sits on `latent_grid_for(orig_shape)`
(padded grid / 16 — it would broadcast silently otherwise), denormalises the
**state** latents only, reshapes to `(B*C_work, Cl, …)`, calls `decode_spatial`
with the plain AE decoder and the matching geometry features, crops the padding,
keeps the first `C` channels, denormalises through the AE's state stats and
applies the fluid mask. There are no DFT residuals or mixers anywhere.

**Full-width velocity network — why the DFT width would be a subspace
restriction.** The DFT's fixed `_SUBNET_SIZES` hidden widths are deliberately
**not** inherited. For three variables and AE size S, `D = 768`, while the DFT
default hidden width is 144: its final `Linear(144, 768)` confines every
velocity to a fixed 144-dimensional subspace — for any vector `a` orthogonal to
that projection's columns, `aᵀ v = aᵀ bias` — so the ODE could only *translate*
those components of its Gaussian initialisation, never remove their noise or
learn their conditional distribution (equal input/output widths do not resolve
this). Here `hidden_size: null` resolves to `D`, rounded **up** to a multiple of
`num_heads`, and an explicit value below `D` is rejected (unless
`latent_skip` or a full-reach knob is set: "Compact velocity nets" below). The build is
`ParamConditionedSubnetwork(in_dim=D, n_params=Hp*P + time_embed_dim,
n_layers=4, num_heads=8, hidden_size=h, param_conditioning="film",
geom_cond_dim=G)`; the output projection keeps its zero initialisation — the
hidden activations are nonzero, so it receives gradients on the very first step,
and the conditioning layers (parameter FiLM, geometry FiLM) start receiving
gradients once it has moved (the unit test asserts exactly this order). This
removes a structural blocker, not a guarantee of sample quality; report the
actual `count_parameters()` (also in `extra_repr`), not the paper's figure.

**Latent skip (`latent_skip: true`) — a DFT-width net.** With
`z_tau = (1-tau) z0 + tau z1` and `z0, z1 ~ N(0, I)` the exact velocity is
`a(tau) z_tau`, `a(tau) = (2tau-1) / (tau² + (1-tau)²)` (`_gaussian_flow_coeff`;
`a(0) = -1`, `a(1) = 1`): the full-rank part of the velocity on z-scored
latents. `latent_skip` adds `v += (a(tau) + Linear(t_emb)) ⊙ z_tau` per latent
channel outside the transformer (`velocity_skip`, zero-initialised, reading the
sinusoidal tau tail of the conditioning vector), like the DFT's
`latent_residual_scale * z` residual, so at init the model *is* the Gaussian
velocity and the transformer only learns the low-rank remainder. It lifts the
`hidden_size >= D` rule: `latent_generator_architecture=channel_skip_h176`
(§38; the default before the compact nets) runs the DFT B width (`hidden_size:
176`, 8 heads of 22, `n_layers: 6`, `mlp_ratio: 4`, `film_hidden: 256`, adaLN:
5.5M trainable on the B AE, versus 246.7M for `full_width`). `latent_skip: false`
(the model default, and absent in older artifacts) builds no extra module, so
old weights load strictly.

The conditioning vector is `concat(z-scored params_hist.flatten (Hp*P),
sinusoidal embedding of tau (time_embed_dim, even))`, fed to the sub-network's
input FiLM (but see adaLN-Zero below); `tau` is scaled by `_TAU_SCALE = 1000` before the standard
sinusoidal embedding (the SD3 / rectified-flow convention) so small `tau`
differences do not collapse. `velocity(z, tau, params_hist, cond)` validates
shapes (`params_hist` is `(B, Hp, P)` in **raw physical units**; z-scored inside)
and refuses `B * Zl*Yl*Xl > max_latent_tokens` — naive global attention
allocates `B*heads*N*N`, and a physical-cell budget alone does not bound it.

**adaLN-Zero velocity net (`velocity_conditioning: adaln`).** The default
`input_film` applies the conditioning vector once, to the input tokens, and
leaves every transformer block unconditioned — weak for a velocity that must
act very differently near `tau = 0` (noise) and `tau = 1` (developed field).
`adaln` builds `AdaLNVelocityNet`
([architectures/latent_velocity_adaln.py](../libs/neural-surrogates/src/neural_surrogates/architectures/latent_velocity_adaln.py),
the DiT design on the vendored `AttentionBlock` / `LlamaMLP` / 3-D sincos
positions): `c = MLP(cond)` of width `film_hidden`; every block and the final
affine-free LayerNorm take shift / scale (/ gate) from `c` through a
zero-initialised `Linear`, and the output `Linear(h, D)` is zero-initialised,
so each block is the identity and the output is `0` at init. Gradients reach
the output projection on step 1, the modulation layers and `geom_proj` on
step 2 and the conditioning MLP on step 3 (tested). Geometry varies per token,
so it cannot ride the global adaLN path: `geom_proj = Linear(G, h)` is added
to every token after the input projection — the same as projecting
`concat(z, geom_cond)`, the usual way spatial conditions enter a diffusion
backbone — with default (non-zero) init. `hidden_size`, the `>= D` rule,
`n_layers`, `num_heads`, `mlp_ratio`, `use_checkpoint`, `max_latent_tokens`
and the precision policy are shared. For `D = h = 1536`, 6 layers,
`mlp_ratio: 4`, `film_hidden: 128`, `Hp*P = 24`: 241.1 M parameters vs
236.4 M for `input_film` (`G = 1536`); the modulation costs ~1.2 M per block
because `c` is `film_hidden` wide, not `h`. A config without the key builds
`input_film`, so existing artifacts rebuild and load unchanged.

**Compact velocity nets with full latent reach** (plan
[latent_generator_compact_full_reach](plans/implemented/latent_generator_compact_full_reach.md)).
The full-width rule above makes the net cost ~H² with H = D: 177–241 M
parameters for the B AE (`D = 1536`). Why a uniformly narrower net does not
work, measured on the `pyudales_realistic` test split (B AE):

* **The latent is high-dimensional.** PCA of the z-scored per-token latents:
  the top 176 components hold 37% of the variance, 90% needs 859 and 99%
  needs 1140; the eigenvalues sit on a plateau near 1 from ~30 to ~1000, and
  ~400 directions fall below 0.1 (down to ~1e-7).
* **The decoder uses ~1100–1300 directions.** Real latents cut to their top-k
  components and decoded: relative L2 error 7.9× the AE's at k = 176, 2.3× at
  1024, 1.08× at 1280. `w` lives mostly in the mid- and low-variance
  directions; filling the unreached ones with unit noise (what a confined
  generator does) gives ~6× the real divergence.
* **A narrow output projection caps quality, not training.** A 176-wide net
  (5.5 M) plateaus at val loss 1.29 from epoch 20; even a perfect generator in
  its trained output span would decode at ~6× the AE error. Width alone does
  not pass W1 either: the 177 M adaLN model passes profile, divergence and
  diversity but has W1 0.093 against a bound of 0.016.
* **A Gaussian alone fails, but gets the small scales right.** Tokens drawn
  iid from the full-covariance `N(μ, Σ)` and decoded fail profile, W1 and
  divergence (it is unconditional), yet on `w` its W1 (0.045) beats the 177 M
  model's (0.086): the trained net gets the low-variance directions wrong.

So the output path must reach all ~1300 useful directions with context, while
attention (the H² part) can stay narrow. The knobs below do that; each is
absent by default, builds nothing then, and old artifacts load strictly. The
config group `latent_generator_architecture` (§38) packages the tested
combinations; its default `compact_h512` is H 512 + `gaussian_skip`.
`hidden_size < D` is accepted only together with one of `head_hidden`,
`adaln_bottleneck`, `gaussian_skip` or `latent_skip`. Only the first two let
the conditioning reach every direction; the skips are fixed per-token flows.
`gaussian_skip` and `latent_skip` are mutually exclusive (every
`latent_generator_architecture` option, §38, sets both explicitly), and
`latent_skip` requires `prediction: velocity`.

| Knob | What it builds | Use |
|---|---|---|
| `gaussian_skip: true` (`gaussian_eig_floor`, default `1e-4`) | buffers `latent_pca_basis` (D×D), `latent_pca_eig`, `latent_pca_mean` of the z-scored state latents, filled with the latent statistics (from the raw second moment, one float64 pass: `compute_latent_normalization`, or the latent cache's per-file outer-product sums — a cache prepared before this knob lacks them and must be re-prepared); 0 trainable parameters | always with a sub-D net: the untrained model already samples `N(μ, Σ)` with the right variance in every direction |
| `head_hidden: W`, `head_layers` (design A, `adaln` only) | a per-token head on `concat(h, z_τ)`: `Linear(H+D → W)`, `head_layers` adaLN MLP blocks at width W, LayerNorm, zero-init `Linear(W → D)`, added to the output projection | narrow trunk (e.g. H 320, 6 layers) + wide head (W 1536, 2 layers): ~19 M |
| `velocity_conditioning: adaln_bottleneck`, `mlp_hidden: M` (design B) | `AdaLNBottleneckVelocityNet`: a D-wide residual stream; per block `LN → Linear(D→H) → attention at H → Linear(H→D)` and a per-token `D → M → D` MLP, both zero-init and gated, adaLN at width D | H 256, 4 layers, M 512: 24.1 M (6 layers: 34.4 M); every block can write any direction with spatial context |
| `prediction: data` | the net predicts the clean sample `x̂`; `v = (x̂ − z_τ) / max(1 − τ, 0.05)`; the loss stays the v-MSE, so val losses compare | narrow nets [Li & He 2025] |
| `time_shift: α` | training draws `σ = 1 − τ` uniformly and warps it, `σ' = ασ / (1 + (α−1)σ)`; `sample()` steps on the same warped grid | α ≈ 3–10 for ~5e5 latent values per sample [RAE; SD3] |

**The Gaussian skip.** With `P`, `λ`, `μ` the buffers, `y = Pᵀ(z_τ − τμ)` and
`m = Pᵀμ`, the exact flow-matching velocity of a per-token Gaussian
`N(μ, P diag(λ) Pᵀ)` under `z_τ = (1−τ) z₀ + τ z₁` is

`v_G = P (m + c(τ) ⊙ y)`,  `c_j(τ) = (τλ_j − (1−τ)) / (τ²λ_j + (1−τ)²)`,

and the model returns `v = v_G + net(...)`. It has no `1/(1−τ)` singularity,
`c_j` is the plain rectified-flow coefficient where `λ_j = 1`, and since the
net's output starts at zero the untrained model *is* the Gaussian. With
`prediction: data` the skip is `x̂_G = μ + P diag(g) y`,
`g_j = τλ_j / (τ²λ_j + (1−τ)²)`. Cost: two D×D matmuls per token per
evaluation. The Gaussian is iid over tokens: spatial structure and the
conditioning still come from the net. `evaluate_latent_generator.py`'s latent
spectrum (§39) shows per eigen-band whether a model gets the variance right.

**Flow objective.** `forward(state, params_hist, geometry, geom_features=None,
*, generator=None)` encodes the normalised target `z1`, draws `z0 ~ N(0, I)`
and one `tau ~ U(0, 1)` per sample (from `generator` when given — the fixed
validation draws), forms `z_tau = (1 - tau) z0 + tau z1`, `v_target = z1 - z0`,
and returns `(velocity(z_tau, tau, params_hist, cond), v_target)`; the trainer
forms the MSE.

**Latent statistics.** `compute_latent_normalization(batches, max_batches=None)`
consumes `(state, geometry, geom_features)` device tuples, encodes **raw**
latents in fp32 and accumulates sums / sums of squares in **float64** over the
batch and spatial axes for every working channel (state first, then geometry
in fold mode); standard deviations are floored at `latent_eps` (`1e-6`),
near-constant channels (`std < 10 * latent_eps`) are warned about, non-finite
stats raise, and `set_latent_normalization(mean, std)` installs them and sets
the `latent_stats_installed` flag. `encode_latents`, `geometry_condition` and
`sample` raise until the flag is set (a trained `state_dict` carries it).
`set_normalization(state_mean, state_std, param_mean, param_std)` installs the
**parameter** stats only — the state stats are accepted for call-site parity
but ignored, because the frozen AE owns them (they travel in its `weights.pt`
and are what its encoder was pre-trained on); `normalize=False` skips the param
stats too.

**Sampling.** `sample(params_hist (B, Hp, P), geometry (*grid) | (B, *grid)
fluid mask, geom_features=None, *, initial_noise=None, generator=None,
num_steps=None, sampler="euler", decode_spatial_mode=None,
decode_halo_size=None) -> (B, C, *grid)` in physical units, obstacles zeroed:
integrate from `tau = 0` to `1` in `num_steps` (default `num_sampling_steps`,
50) equal intervals, then `decode_latents`. `sampler`:

| `sampler` | Step | NFE |
|---|---|---|
| `euler` (default) | `z += dt * v(z, i*dt)` | `num_steps` |
| `heun` | explicit trapezoidal: `v0 = v(z, i*dt)`, `v1 = v(z + dt*v0, (i+1)*dt)`, `z += dt/2 * (v0 + v1)` — the full step on **every** interval, `tau = 1` included (the velocity is defined there; nothing is skipped) | `2 * num_steps` |

NFE = velocity-network evaluations (`SAMPLER_NFE_PER_STEP`); compare samplers
at equal NFE, not equal steps. Pass
`initial_noise` `(B, D, Zl, Yl, Xl)` for reproducible per-member noise **or** a
`generator`; both at once is rejected. Fixed seeds guarantee identical initial
noise per member, not bitwise-identical kernels across batch sizes / devices;
the tests use tolerances.

**Decode-time spatial policy (evaluation probe).** `decode_latents(z, cond, *,
spatial_mode=None, halo_size=None)` and `sample(…, decode_spatial_mode=,
decode_halo_size=)` decode the **same** latents with another decoder policy;
`None` is the AE's trained one, unchanged. A local-mode AE decodes each tile
independently, so generated latents of neighbouring tiles must agree almost
exactly or the field shows seams on the tile grid; the override separates such
decoder seams from generator errors. The latent grid is always the trained
mode's (`latent_grid_for`: padded to the crop for local/halo, to 16 for
global), and the branch features (`_full_grid_feats`) sit on that same padded
grid, so no mode needs latents or features re-padded:

| Decode mode | What the decoder sees |
|---|---|
| `local` | each `encoder_crop_size` core alone |
| `local_blend` | `local`, then the decoded fields go through `TadpoleAE.blend_shifted_tilings` (§26); needs an AE trained `local` or `local_blend` (identical latents, so each overrides the other), `ValueError` otherwise. The blend reuses `cond.decoder_geom_feats` (tiling A's branch features) and re-runs a geometry branch only for 8-cell shifts (crop 16), on `cond.geom_features`: the SDF features `encode_latents` / `geometry_condition` were given or, if none, computed from the caller's mask (a bool mask gives other SDF features than the fp32 `cond.mask`) |
| `halo` | each core plus `halo_size` (default the AE's; nonnegative multiple of 16) latent cells of context, clipped at the padded edge; output keeps the core. `halo_size: 0` equals local |
| `global` | the whole padded latent grid at once (padding latents included — they are the encodings of the zero-padded input), cropped afterwards |

When the padded grid is not a multiple of the crop (an AE trained `global`),
local / halo give the last tile along an axis fewer cells rather than inventing
latents to fill it. Caveat: the decoder was trained in **one** policy; the
others compute a different function (§26 "Spatial processing": the frozen AE is
a function of its training tile), so an override's own AE reconstruction
(`ae_recon_decode_<mode>` in §39) is the baseline to judge it by, not the
trained `ae_recon`.

**Shifted-tiling re-projection (seam reduction, local AEs).** The
`local_blend` decode (`decode_latents(…, spatial_mode="local_blend")`,
`sample(…, decode_spatial_mode="local_blend")`, or an AE configured
`local_blend`) reconstructs the decoded field again on half-tile-shifted
tilings and blends it into the seams; the algorithm is described with the AE
in §26 "Spatial processing". The latents are unchanged (`return_latents`
returns the same `z` as `local`); only the decoded fields differ, and no
velocity-net evaluations are added.

Measured on the trained `lg_b_realistic` (B AE with a geometry branch, crop
`[16, 32, 32]`), pyudales_realistic test split, 16 snapshots, one seed — seam
ratio per axis z / y / x (§39):

| Source | z | y | x |
|---|---|---|---|
| `real` | 0.83 | 1.02 | 0.98 |
| `ae_recon` | 0.98 | 1.27 | 1.30 |
| `ae_recon` + blend | 0.81 | 1.01 | 0.97 |
| `generated` | 1.63 | 2.41 | 2.92 |
| `generated` + blend | 1.05 | 1.51 | 1.40 |

The blend brings the AE reconstruction back to `real` on every axis and cuts
the generated fields' excess over `real` by 65–80 %, but does not remove it.
Side effects on the generated fields: spectra LSD 1.57 → 2.33 dB, W1
0.054 → 0.049, divergence RMS 0.0343 → 0.0307, profile RMSE 0.073 → 0.074. A
second blend pass (seam ratio 1.33 → 1.23 for double the cost) or a narrower
blend band (unchanged) did not help materially.

**Precision policy.** The frozen encoder, geometry conditioning, latent
statistics and the whole sampling loop always run in **fp32** with
`torch.autocast(enabled=False)` around them; only the velocity network sees the
caller's (bf16) autocast during training. A cast *after* a bf16 encoding would
not recover fp32 latents, which is why autocast is disabled explicitly rather
than left to the caller.

The training task forces `dataset.dtype: float32`. Use `trainer.amp` /
`amp_dtype` for mixed precision of the velocity network; the data dtype never
casts the frozen AE.

**Self-contained artifact.** `ae_kwargs` (a plain, YAML-serialisable dict) and
`ae_fingerprint` are recorded at build time, and the generator's own
`state_dict` carries the frozen `ae.*` weights plus every buffer. Deployment
rebuilds with `skip_pretrained_load=True, ae_kwargs=...` — no AE directory, no
HF download — and loads one `weights.pt` strictly (§38).

### 37. `LatentFlowMatchingTrainer` — the flow-matching loss

[training/flow_matching.py](../libs/neural-surrogates/src/neural_surrogates/training/flow_matching.py)
reuses `BaseTraining`'s machinery (device/AMP, warmup+cosine LR, grad clip,
early stopping, checkpoint/resume, `metrics.csv`, best weights) exactly as
`AutoencoderTrainer` does — no pushforward curriculum, no `_final_loss`, no
discriminator. `_forward` computes one flow-matching draw on a
`SnapshotHistoryDataset` batch:

```
v_pred, v_target = model(state, params_hist, geometry, geom_features)   # under _autocast()
loss = loss_fn(v_pred.float(), v_target.float())                       # fp32, outside autocast
```

**fp32 MSE including padding.** `mask_loss` (the fluid-cell masking every
physical-space trainer here uses) is meaningless for this objective and
ignored: the regression target lives on the AE's latent grid, one token per
16³ block of *padded* cells, so there is no per-voxel fluid indicator. The loss
deliberately covers every state-latent channel at every latent position,
padded ones included — latent attention and halo decoding propagate errors at
padded positions into the retained domain, so leaving them untrained would not
be harmless. Padding sensitivity is an evaluation item (§39).
The `loss` config defaults to `torch.nn.MSELoss`; alternative experimental
losses must return a scalar over the same latent tensors.

**Deterministic validation.** The objective is stochastic (a fresh `z0` and
`tau` per sample), so a validation loss drawn with the training RNG would ride
on sampling noise and make best-weight selection / patience meaningless.
`_validate` therefore (i) requires a loader whose example order is fixed — a
`RandomSampler` or a custom batch sampler with `shuffle=True` is rejected at
construction, since re-seeding the flow draws alone would not fix a reshuffled
order — and (ii) draws its noise and flow times from a dedicated
`torch.Generator` on the model's device, re-seeded from `val_seed` at the start
of every pass. Training keeps the global RNG (`generator=None`), so validation
never perturbs the training stream; two passes on the same weights return
identical losses (tested).

**Construction and resume guards.** At construction the trainer checks the model
is generator-shaped (`ae`, `latent_stats_installed`, `velocity_net`), that no AE
parameter is thawed, that the optimizer holds only `requires_grad` parameters and
none of the AE's (weight decay on frozen tensors would still move them), and
that both loaders yield at least one batch (a `TrajectoryBatchSampler` with
`drop_last=True` and fewer samples per trajectory — per grid shape with
`group_by: grid` — than its batch size is the usual way to get an empty
loader). The latent mean/std are model buffers, so
`weights.pt` and `checkpoint.pt` both carry them and `BaseTraining.fit` restores
them on resume; they must be installed *before* training and are never
recomputed here. `fit()` refuses to resume from a checkpoint whose
`latent_stats_installed` is missing/`False` (it would silently train on identity
statistics) and re-checks the flag before and after training.
`prepared_batches(loader)` yields the `(state, geometry, geom_features)` tuples
`compute_latent_normalization` consumes, through the very same
`_prepare_snapshot_batch` the training step uses, so the statistics are
estimated on exactly what the objective later encodes.

### 38. Config + script + artifacts

`train.py --config-name surrogate/train_latent_generator`
([train_latent_generator.yaml](../configs/surrogate/train_latent_generator.yaml),
`_latent_generator` in [tasks.py](../scripts/utils/tasks.py)):

```bash
pixi run -e dev python scripts/surrogate/train.py --config-name surrogate/train_latent_generator \
    autoencoder_dir=model_weights/tadpole_ae_s paths.data_dir=training_data/pyudales_idealized \
    'dataset.param_vars=[inflow_angle,velocity_magnitude]' \
    latent_generator_architecture=compact_wide_head
```

**Velocity-net architecture.** The config group
[latent_generator_architecture/](../configs/latent_generator_architecture/)
picks the velocity net (`latent_generator_architecture=<option>`; default
`compact_h512`). Each option sets its own default run `name` (so switching
never resumes another net's checkpoint; `name=` on the CLI still wins) and all
of `hidden_size`, `n_layers`, `velocity_conditioning`, `latent_skip` and
`gaussian_skip`, plus its own extras; the base config keeps only the shared
keys. Trainable parameters on the B AE (D = 1536):

| Option | Net | Params | Default `name` |
|---|---|---|---|
| `compact_h512` (default) | uniform H 512, 6 layers, adaLN + Gaussian skip | 31.96M | `latent_generator_compact_h512` |
| `compact_wide_head` | design A: H 320, 6 layers + head W 1024 × 2, Gaussian skip | 27.56M | `latent_generator_compact_wide_head` |
| `compact_bottleneck` | design B: `adaln_bottleneck`, H 256, 4 layers, `mlp_hidden` 512, Gaussian skip | 26.75M | `latent_generator_compact_bottleneck` |
| `channel_skip_h176` | H 176, 6 layers, `latent_skip` (PR #221's former default) | 5.5M | `latent_generator_s_h176` |
| `full_width` | `hidden_size` = D, adaLN, no skip (not the 177M run's shared settings) | 246.7M | `latent_generator_full_width` |

`gaussian_eig_floor`, `prediction` and `time_shift` stay outside the group
(absent = off; add them as `+architecture.<key>=...`). `compact_h512` is the
default because on `pyudales_realistic` it gave the best samples of the compact
nets (W1 0.042 vs 0.093 for the 177M adaLN, better profiles), though none
passed the W1 check; `prediction: data` and `time_shift` did not help
([plans/latent_generator_compact_full_reach.md](plans/implemented/latent_generator_compact_full_reach.md) §3, Phase 2 results).
The seed-ensemble evaluation (§39a) confirms it: `compact_h512` ties with its
`prediction: data` variant and beats the other compact nets
([research/latent_generator_final_2026-10.md](research/latent_generator_final_2026-10.md)).

**Default trained generator.** That `compact_h512` run (plan R3, trained as
`lg_b_realistic_h512_l6`) is `model_weights/best_latent_flow_matching_realistic`:
the default `model_dir` of the `latent_generator` and
`latent_generator_ensemble` eval blocks and of the latent generator eval jobs.

| Block | Contents |
|---|---|
| `autoencoder_dir` | the AE export (needs a geometry path, §36) |
| `architecture` | `TadpoleLatentGenerator`, shared keys: `param_history_steps: 12` (`Hp`), `num_heads`, `time_embed_dim`, `film_hidden`, `mlp_ratio`, `use_checkpoint`, `normalize`, `num_sampling_steps: 50`, `latent_eps`, `max_latent_tokens: 4096`. The group above adds `hidden_size` (`null` → `D`; below `D` needs `latent_skip`, `gaussian_skip`, `head_hidden` or `adaln_bottleneck`), `n_layers`, `velocity_conditioning` (`adaln`, `adaln_bottleneck` or `input_film`, §36; absent → `input_film`), `latent_skip`, `gaussian_skip` and the design knobs |
| `dataset` | `SnapshotHistoryDataset`: `param_vars` (the ordered conditioning schema — include *every* varying forcing parameter needed to distinguish target states), `param_history_steps: ${architecture.param_history_steps}`, `constant_prehistory: true`, `cadence_rtol: 0.1` |
| `latent_cache` | `output_root: null` (a dir: train on precomputed latents, below), `prepare_only: false` |
| `latent_stats` | `max_batches: 50` train batches, `seed: 0` (without a cache) |
| `physical_metadata` | `units` (one entry per state **and** parameter variable), `coordinate_order: [z, y, x]`, `geometry_mask_convention` (must equal `MASK_CONVENTION`, which deployment checks), `notes` |
| `trainer` | `LatentFlowMatchingTrainer`, `val_seed: 0`; `amp` wraps the velocity net only |
| `optimizer` | AdamW, `weight_decay: 1.0e-2`, handed only the velocity-net parameters |
| `batch_sampler` | `batch_size: 16`, `cell_budget: 393216`, `group_by: grid`: a batch mixes the frames of every trajectory on one grid shape (§6) instead of one trajectory's correlated frames; tokens per batch are still `B * Zl*Yl*Xl` of one shape, so `max_latent_tokens` bounds it as before. Validation keeps `shuffle: false`, a fixed order |

The task takes `state_vars` / `sdf_features` / `sdf_clamp_cells` from the AE
export (the frozen encoder only understands its own inputs) and forces
`dataset.dtype: float32`; builds the model with `pretrained_ae_dir`; installs
the split's **param** stats and the conditioning schema
(`set_conditioning_schema(param_names, history_dt_seconds)`); stamps the
architecture with `skip_pretrained_load: true`, `pretrained_ae_dir: null`,
the resolved `ae_kwargs`, `hidden_size` and `mlp_ratio`, plus the resolved
`dataset.param_vars`; writes the `generator:` block below; saves `config.yaml`
**before** `fit()`; and, just before fitting, estimates the latent statistics
on `max_batches` seeded-shuffle train batches through
`trainer.prepared_batches`.

**Latent cache (optional).** The frozen encoder is deterministic (latent type
pinned to `mode`, whole frames, no crops), yet without a cache it re-encodes
every frame at every step in fp32: about 8x the velocity net's FLOPs, plus a
whole-frame read of the source data. With `latent_cache.output_root` set the
task first makes (or validates) a cache of the raw latents there
([datasets/latent_cache.py](../libs/neural-surrogates/src/neural_surrogates/datasets/latent_cache.py)
`prepare_latent_cache`): per trajectory and split, the raw state latents of
all frames (float32 `(T, D, Zl, Yl, Xl)`, memory-mapped) and the raw geometry
conditioning, plus the latent statistics over every saved train frame, which
replace the `latent_stats` estimate. It reads each trajectory once in source
time chunks and encodes it one frame at a time through `_encode_raw`, as
training does. A manifest of the AE fingerprint and `ae_kwargs`, the source
files and the dataset settings makes an interrupted run resume and refuses a
changed autoencoder or data (pick a new dir) — including the same AE
configured `local_blend` instead of `local`, although its latents are
identical (the manifest keys on `ae_kwargs`); `LatentCacheDataset` checks the
sources again when training starts. Training then reads `LatentCacheDataset` items (`latent`, `geom`,
`params_hist`) and calls `forward_cached`, which is `forward` minus the
encoder, so the objective is unchanged. `latent_cache.prepare_only=true`
encodes and exits (`job_scripts/<machine>/surrogate_prepare_latents.slurm`, a
GPU job, see [job_scripts.md](job_scripts.md)); `config.yaml` keeps the source data, so
evaluation and deployment still encode from states. A complete cache is
validated without locking or writing, so several runs can share it and it may
be read-only; fingerprints are size and mtime, so permission changes or
`rsync -a` keep it valid. As for `prechunk`, the lock is node-local on BeeGFS:
run one preparation per directory and submit training with `--dependency`.

**Artifact layout** (`model_weights/<name>/`): `config.yaml`, `weights.pt`
(best-val **full** state dict: velocity net + frozen `ae.*` + every buffer),
`checkpoint.pt`, `metrics.csv`, `best_val.json`. The `generator:` block, as
written by `_generator_block` and read by the deploy side:

```yaml
generator:
  physical_schema:
    state_vars: [u, v, w]                 # ordered channel layout of the generated field
    param_vars: [inflow_angle, ...]       # ordered; deployment reads CURRENT values in this order
    param_history_steps: 12
    history_dt_seconds: 5.0               # the split's median saved cadence
    units: {u: m/s, v: m/s, w: m/s, inflow_angle: deg, ...}
    coordinate_order: [z, y, x]
    geometry_mask_convention: "blanking: 1 = obstacle; model fluid mask = 1 - blanking"
    boundary_conditions: "<physical_metadata.notes>"
    constant_forcing_notes: ""
    grid: {nz, ny, nx, dz, dy, dx, bounds: [[x0, x1], [y0, y1], [z0, z1]], dims, first_center}
    # train-split unique geometries; mask_sha256 = sha256 of the uint8 fluid
    # mask in (z, y, x) order, so a relocation of the same obstacles (identical
    # shape AND fluid_cells) is not mistaken for a trained geometry
    supported_geometries: [{shape: [nz, ny, nx], fluid_cells: <int>, mask_sha256: <sha256>, grid: {...}}, ...]
  ae_fingerprint: <sha256 of the AE export's weights.pt>
  ae_dir: <provenance path of the AE export>
  sampling: {num_steps: 50}               # the Euler step count
```

Each supported geometry carries its own `grid`, read from that state file's
coordinates (spacing = median coordinate step, `bounds` = cell edges) rather
than the corpus `config.yaml` `domain` block, which for a random-geometry
corpus is the case template, not the grid any trajectory ran on. The
top-level `grid` is the first one (legacy artifacts have only that).
Deployment rebuilds with `instantiate(cfg.architecture,
n_state_channels=len(state_vars), n_params=len(param_vars))` + a strict
`load_state_dict(weights.pt)` — no AE dir, no data.

**Fine-tuning a trained generator** —
[finetune_latent_generator.yaml](../configs/surrogate/finetune_latent_generator.yaml)
(on top of `train_latent_generator.yaml`, default: `best_latent_flow_matching_realistic`
on `pyudales_barcelona_finetune`). A `pretrained_dir` (a generator output
folder) makes `task: latent_generator` take that folder's `architecture`
and start from its `weights.pt`. `autoencoder_dir` must be the autoencoder it was
trained on: its `weights.pt` sha256 must equal the saved `generator.ae_fingerprint`,
otherwise the run raises, as it does when the new data's `param_vars`,
`param_history_steps` or frame step differ from the saved `physical_schema`.
The pretrained param and latent normalization are kept
(`recompute_normalization: true` recomputes both from the new data). The
`generator` block is rebuilt from the new data, and `supported_geometries`
lists the pretrained generator's geometries plus the new corpus's; spin-up
refuses geometries outside them. A `trainable_modules` entry that matches no
parameter raises.
`method: full` trains the whole velocity net; `method: lora` (the config's
default) freezes it and trains low-rank adapters (the `lora:` block, as for
`finetune_stepper`, §23) plus the modules listed in `trainable_modules`, through
the same code path (`_finetune_method` in
[tasks.py](../scripts/utils/tasks.py)). There is no LoRA preset for
`TadpoleLatentGenerator`: `lora.target_modules` is a regex over the velocity
net's Linears and must not match the frozen autoencoder (the trainer refuses
trainable AE parameters). The config adapts the attention and MLP Linears of the
adaLN blocks (rank 16, fused) and trains `velocity_net.cond_mlp` and
`velocity_net.geom_proj` fully; another `velocity_conditioning` needs its own
regex. The latent statistics act on the base model, and
`weights.pt` is the merged plain state dict, so the spin-up rebuilds and
strictly loads it as any trained generator; the adapters go to `adapter/`
(LoRA deltas only, without the `trainable_modules`: `weights.pt` is the
fine-tune). `method: lora` without `pretrained_dir` raises. A latent cache works as for training;
make a new `latent_cache.output_root` for the new data with the same overrides
and `latent_cache.prepare_only=true`. Without `pretrained_dir` (the default)
nothing changes.

### 39. Evaluation and acceptance gate

**Statistical acceptance precedes assimilation** (plan 07 §3): a low flow
loss alone does not establish a useful spin-up distribution, and AE
reconstruction error bounds nothing about generation or rollout error.
[scripts/surrogate/evaluate_latent_generator.py](../scripts/surrogate/evaluate_latent_generator.py)
(block `latent_generator` of [eval.yaml](../configs/surrogate/eval.yaml))
rebuilds the generator from `model_dir`, reinstalls its conditioning schema,
and compares, on up to `max_snapshots` held-out snapshots (`split: test`,
spread over the trajectories) under matched geometry and history:

* `real` — the held-out states;
* `ae_recon` — encode/decode through the frozen AE: the best the decoder can
  do, and the baseline generation error is judged against;
* `generated` — `sample()` with the true history, `num_noise_seeds` draws;
* `generated_const_history` — the **cold-start** case deployment uses (the
  last parameter row repeated `Hp` times);
* the conditioning probes `generated_shuffled_history` (histories permuted
  between snapshots) and `generated_omitted_history` (the training-mean
  parameters), and one `generated_steps<k>` per entry of `num_steps_sweep`;
* with `samplers` (e.g. `[euler, heun]`) the step sweep runs per sampler:
  `generated_<sampler>_steps<k>` for samplers other than `sampler` (the
  main samples' sampler, default `euler`). `step_sweep` rows in
  `summary.json` record `sampler`, `num_steps` and `nfe`; `step_sweep.png`
  plots against NFE, one line per sampler. `num_steps` sets the main
  samples' step count (`null`: the model's `generator.sampling.num_steps`);
  Heun at 25 steps beat Euler at 50 (equal NFE) on the three realistic nets compared (R1–R3);
* with `decode_modes` (e.g. `[local, halo, global]`, halo from
  `decode_halo_size`, default the AE's), per mode that differs from the trained
  policy: `generated_decode_<mode>` (the same noise seeds — so the same latents
  — as `generated`, decoded that way) and `ae_recon_decode_<mode>` (the real
  latents decoded that way). Comparing the two isolates decoder effects (tile
  seams) from generator effects (§36, decode-time spatial policy). They join
  `metrics.csv`, `summary.json`, the profile / histogram / spectrum figures
  (mode-coloured; AE dotted) and the `states_*.png` rows. `local_blend` (a
  `local` AE only; not in the default list) decodes locally and blends
  half-tile-shifted tilings near the seams (§36), which reduces them:
  `generated_decode_local_blend` / `ae_recon_decode_local_blend` (cyan).

```bash
pixi run -e dev python scripts/surrogate/evaluate_latent_generator.py \
    latent_generator.model_dir=model_weights/latent_generator_compact_wide_head \
    latent_generator.rollout_stepper_dir=model_weights/dft_s
```

**Metrics** — fluid cells only, with each trajectory's own `dz/dy/dx`, per
source and per grid, merged across trajectories on the same grid: mean and
fluctuation-RMS vertical profiles; pooled per-component histograms and the
1-Wasserstein distance to `real`; 1-D energy spectra along `x`; Reynolds
stresses (diagonal and cross terms); divergence on a **stencil-valid** fluid
mask (cells whose six face neighbours are all fluid); diversity across noise
seeds against the real pairwise spread; and sampling time per step count.
With a tiled AE (`local`, `local_blend` or `halo`) every source also gets the **seam ratio**
(`ge.tile_seams` / `ge.seam_ratios`): per axis longer than the AE's
`encoder_crop_size`, the mean |difference| of adjacent cells across interior
tile-border faces (at `k * crop`) over that across all other faces, both cells
fluid, averaged over the tiled axes — `seam_ratio_<var>` and their mean
`seam_ratio`; 1 = no seam (`real` is the reference), nan when no axis is tiled.
`seam_ratio_axis_<z|y|x>` is one axis's ratio, averaged over the variables (nan
when that axis is not tiled). A mean gradient along an axis biases its ratio
(real fields give 0.83 along z, the wall-normal profile), so compare each axis
with the same axis of `real`, not with 1.
`evaluate_autoencoder.py` reports the same ratios for every tiled AE: its
`metrics.json` gains `spatial_mode` (the evaluated one; `autoencoder.spatial_mode`
overrides the trained one, e.g. `local_blend`) and `seams` (the ratios of
truth and reconstruction).
With `rollout_stepper_dir` a trained stepper is rolled out `rollout_steps`
from real, AE and generated fields.

**The gate is declared, not eyeballed** (`aggregate_report` in
[generator_evaluation.py](../libs/neural-surrogates/src/neural_surrogates/generator_evaluation.py)):
each generated-vs-real number must lie within its `acceptance` factor
(`profile_rmse_factor`, `w1_factor`, `divergence_factor`) times
`max(AE baseline, held-out bootstrap variability)` (`bootstrap_resamples`),
and the diversity must reach `diversity_min_ratio` of the real spread (near
zero is mode collapse). A non-finite number is a failure. The verdict is
printed as `PASS` / `FAIL: …` and written to `summary.json`. The gate judges
`generated` against `ae_recon` only — the sampler and decode-mode variants are
diagnostics.

The real pairwise spread (so the diversity ratio) and the Reynolds stresses
need several snapshots **per grid**: with one per grid (e.g. `max_snapshots: 8`
over 7 test grids) they are NaN, a gate failure; the default is 64.

**Latent spectrum** (`latent_spectrum: true`, the default; one extra encoder
pass). The physical metrics cannot say *which latent directions* a generator
gets wrong. `ge.latent_spectrum` fits the PCA basis (centred covariance) of
the real snapshots' normalised per-token state latents (`encode_latents(...).z`,
padding tokens included) and measures the generated latents' variance along
the same directions. Per eigen-band (components 1–32, 33–256, 257–768,
769–1024, 1025–D, cut at `D`) the **geometric mean** of generated / real
variance becomes `latent_var_ratio_<lo>_<hi>` on the `generated` row of
`metrics.csv` and in `summary.json` (`latent_spectrum`, with both full
spectra); `latent_spectrum.png` plots them. The geometric mean keeps the
near-empty tail (real variance down to ~1e-7) from being swamped by the band's
largest directions. A ratio well above 1 in the tail bands is the signature of
a velocity net that cannot reach those directions (§36, "Compact velocity
nets"). The generated latents are the sampled ones, before decoding
(`sample(..., return_latents=True)`; `"latents": "sampled"`).

Outputs in `latent_generator.output_dir`: `summary.json`, `metrics.csv`,
`states_*.png`, `profiles.png`, `histograms.png`, `spectra.png`,
`divergence.png`, `step_sweep.png`, `latent_spectrum.png` and
`rollout_transients.png` (with a rollout stepper).

The metric functions are pure numpy over `(N, C, nz, ny, nx)` stacks and a
fluid mask — no Hydra, no files, no model — so each is unit-tested on analytic
fields. They deliberately do not import `libs/evaluation`: that library is a
leaf the *scripts* depend on, while `neural_surrogates` declares only numpy /
xarray / torch.

### 39a. Against the solver's seed ensemble

The held-out snapshots of §39 mix geometries, parameters and time, so their
"real" distribution is a mixture and nothing tests the *conditional*
p(x | geometry, parameters) the generator samples. A seed ensemble (§3a) is
that conditional: per test geometry, 63–64 spun-up states with the geometry,
parameters and spin-up of test trajectory XXXX (`state/sample_XXXX/
member_YYYY.nc`), differing only in their seeds, at the reference's first
frame. Its generator conditioning is `params_hist_for(traj, 0)` (the first
parameter row repeated, `constant_prehistory`).
[scripts/surrogate/evaluate_latent_generator_ensemble.py](../scripts/surrogate/evaluate_latent_generator_ensemble.py)
(block `latent_generator_ensemble` of [eval.yaml](../configs/surrogate/eval.yaml))
compares, one geometry at a time:

* `real` — the members, read like the corpus loader reads a frame, on the
  reference corpus's test split (`data_dir`, or the ensemble's own
  `data.seed_ensemble.reference_dir`). Each member's `reference_sample`,
  `geometry` and obstacle mask are checked against the trajectory;
* `ae_recon` — each member through the frozen AE (the decoder floor);
* `generated` — `num_draws` (64) draws, Heun 25 steps by default;
* `generated_shuffled_params` — `probe_draws` (16) draws with the next test
  trajectory's t = 0 history: does the ensemble respond to the parameters?

Draw `k`'s initial noise is drawn on the CPU from a seed that depends only on
(`seed`, sample, `k`) (`sample(initial_noise=...)`), so it does not depend on
the batch size or device, every model sees the same noise (common random
numbers: paired model differences) and probe draw `k` reuses draw `k`'s noise.

**Metrics** (`generator_evaluation`, per geometry and variable, fluid cells).
With 64 vs 64 samples every distance has a finite-sample size, so each one is
an unbiased estimator (0 or 1 when the distributions agree) or reported next
to a **split-half floor**: the metric between disjoint random halves of the
members (`num_splits` splits, `split_half_floor`), with the source's value at
the same size (a half-size subset of the source against the other half).

| Metric | Function | Reads |
|---|---|---|
| `bias_raw/debiased/standardised` | `mean_bias` | `mean (mu_S - mu_R)^2`, minus its noise `var_S/n_S + var_R/n_R`, over `mean var_R` |
| `spread_ratio`, `spread_corr`, `spread_log_rms` | `spread` | `sqrt(sum var_S / sum var_R)` (global and per height); correlation of the sigma maps; RMS of `log(sigma_S/sigma_R)` |
| `crps`, `crps_ratio` | `fair_crps` | fair CRPS at `num_points` fixed fluid cells (`select_points`), each member as truth, over the leave-one-out CRPS of the members (1 = the solver) |
| `rank_chi2`, `rank_outer` | `rank_histogram` | randomised ranks in `rank_bins` bins: U shape = under-dispersed, hump = over-dispersed; outer-bin mass, flat `2/rank_bins` |
| `energy_distance(_rel)` | `rms_distances`, `energy_distance` | U-statistic energy distance of the whole fields (RMS over u, v, w and fluid cells), relative to the members' mean pairwise distance |
| `w1_points_half` | `pointwise_w1` | per-point marginal W1 at matched size |
| `diversity_ratio` | from `rms_distances` | mean pairwise distance of S over that of R |
| physics | `profiles`, `spectra`, `reynolds_stresses`, `divergence`, `compare_to_real` | like-for-like now: one geometry and forcing |
| `latent_var_ratio_*` | `latent_spectrum` | generated vs encoded-member latent variance per eigen-band |
| `seam_ratio*` | `tile_seams`, `seam_ratios` | tile seams on the AE's tile grid (tiled AE), per variable and per axis (`seam_ratio_axis_<z\|y\|x>`), as in §39 |

`decode_modes` (default `null`; e.g. `[local_blend]`) adds, per mode that
differs from the AE's, `generated_decode_<mode>` (the same noise as
`generated`) and the paired `ae_recon_decode_<mode>`, named as in §39 (a halo
decode uses the AE's `halo_size`) and scored like `generated` / `ae_recon`;
`summary.json` records the modes run (`decode_modes`).

The `real` row of the outputs holds the floors (leave-one-out CRPS and rank
histogram, split-half `*_half` values and their `*_half_std`); `*_half` on a
source row is the matched-size value. `ae_recon` is paired with the members
(member `i` is the reconstruction of truth `i`): it is never scored against
its own truth (`exclude_self`, `paired`, `diff_var`). Aggregates are the mean
over geometries with a geometry-bootstrap 95 % CI (`bootstrap_ci`).

Member 0 keeps the reference's seeds, so it *should* reproduce frame 0 of the
reference trajectory. This is checked, not assumed, and only reported:
`summary.json` records `member0_check` per geometry (per variable the max and
RMS difference over fluid cells and the RMS over the median distance between
two members, plus the member's parameters minus the history's last row), and
the maxima `member0_max_abs_diff` / `member0_rms_diff_over_median_pair`.

About 0.01–0.1 % of the fluid cells (enclosed courtyards) are exactly constant
across the members. They are left out of the sigma-map correlation and the log
ratio (`spread`), and the fixed points are drawn only where the members vary
(`zero_variance_cells` on the `real` row). The split-half floors use
`num_splits` (200) splits for the cheap metrics (energy distance from the
distance matrix, per-point W1) and `num_field_splits` (16) for the full-field
spread and bias. With ~1 M fluid cells per field these sampling floors are tiny
(10-geometry null std ≈ 0.0015 in spread ratio, 0.0002 in CRPS ratio), so the
geometry-bootstrap CI of the paired model differences is what decides; the
comparison bolds the differences whose CI excludes 0.

Outputs in `output_dir` (default `<model_dir>/eval_seed_ensemble`):
`summary.json`, `metrics.csv` (geometry × source, plus `mean` rows),
`arrays/sample_XXXX.npz` (per-height spread ratio and standardised bias, rank
counts, sigma maps at z index nz/4), `spread_ratio_profiles.png`,
`rank_histograms.png`, `std_maps_sample_XXXX.png`.
[scripts/surrogate/compare_latent_generator_ensembles.py](../scripts/surrogate/compare_latent_generator_ensembles.py)
(block `latent_generator_ensemble_compare`, CPU) reads several of them and
writes `comparison.csv`, `comparison.md` (generated per model, the AE row and
the floors), `paired_differences.csv` (model minus `reference` per geometry,
bootstrap CI) and `spread_ratio_profiles.png`, `rank_histograms.png`,
`scores.png`, `paired_differences.png`.

```bash
pixi run -e dev python scripts/surrogate/evaluate_latent_generator_ensemble.py \
    latent_generator_ensemble.model_dir=model_weights/best_latent_flow_matching_realistic \
    latent_generator_ensemble.ensemble_dir=training_data/pyudales_realistic_seed_ensemble
pixi run -e dev python scripts/surrogate/compare_latent_generator_ensembles.py \
    'latent_generator_ensemble_compare.eval_dirs=[model_weights/lg_a,model_weights/lg_b]'
```

On DelftBlue, `surrogate_evaluate_latent_generator_ensemble.slurm` is an array
over the compact generators and `surrogate_compare_latent_generator_ensembles.slurm`
compares them ([job_scripts.md](job_scripts.md)). Plan:
[latent_generator_seed_ensemble_eval.md](plans/implemented/latent_generator_seed_ensemble_eval.md).

### 40. Deployment: `spinup_source: generative`

[generative_spinup.py](../libs/neural-surrogates/src/neural_surrogates/generative_spinup.py)
provides `GenerativeSpinup`, the reusable loader/sampler both
`NeuralSurrogateForwardModel` (single member) and
`NeuralSurrogateEnsembleForwardModel` (batched) call; it is configured by the
nested `forward_model.generative_spinup` block of
[configs/model/neural_surrogate.yaml](../configs/model/neural_surrogate.yaml):

```yaml
forward_model:
  spinup_source: generative
  generative_spinup:
    model_dir: null          # a train_latent_generator export (config.yaml + weights.pt)
    template_path: null      # NetCDF with canonical coords + an explicit `blanking` mask
                             # (null: built from the grid and stl_path)
    allow_unseen_geometry: false  # accept a mask/grid outside supported_geometries
    seed: 0                  # base seed; member i's noise is seeded by (seed, i)
    sample_batch_size: 8     # members sampled per generator call (memory bound)
    num_sampling_steps: null # Euler steps; null -> the artifact's validated default
    # AE decode mode of the samples; null -> the AE's own. local_blend on a local
    # AE reduces tile seams, at the cost of slightly smoother small scales near
    # them (docs/neural_surrogates.md §36).
    decode_spatial_mode: null
    expected_units: null     # optional {variable: unit} map asserted against the artifact
    save_diagnostics: false  # ignored by the current DA scripts (see below)
```

`model_dir` / `template_path` default to `null` rather than `???` so every
composition that never uses generative mode still resolves; the surrogate
validates them at construction **only** in this mode (`_build_generative_spinup`
also pops `save_diagnostics`, a run-script concern, and passes its own `device`,
`dtype`, `default_params` and `geometry_var` through). `GenerativeSpinup`
itself is a lazy handle — `config.yaml`, weights and template load on the first
`generate` — so constructing one is free and an ensemble shares a single
instance read-only across members.

| Concern | Behaviour |
|---|---|
| **Template from the grid** | With `template_path: null` the surrogate builds the template in memory (`_grid_template`): cell-centred `(z, y, x)` coords from its `nx/ny/nz/bounds`, zero state variables and `blanking = 1 - stl_to_fluid_mask(stl_path)`, handed to `GenerativeSpinup(template=...)`, which validates it exactly like a file. Without an `stl_path` as well, construction raises. A new geometry's mask is in no `supported_geometries`, so this needs `allow_unseen_geometry`. |
| **Unseen geometries** | `allow_unseen_geometry: true` accepts a mask or grid that is not in `supported_geometries` (or a supported mask on an untrained grid) with a `RuntimeWarning` (once: the template loads once) instead of raising; only the cell spacing is then checked against the artifact's `grid` (`dz/dy/dx`), shape and bounds are free. All other checks (mask convention, binary mask, units, conditioning schema) stay, and a supported geometry still takes the full grid check. The sample is out of distribution: no held-out geometry evaluation backs it. Default `false` is unchanged behaviour. |
| **Template requirements** | `template_path` is a NetCDF carrying the canonical coordinates and an explicit obstacle mask (`blanking`); its velocity values are **never** used, obstacles are never inferred from generated zeros, and a training snapshot may serve (for its metadata only). It is canonicalised through `_to_regular_grid`, reduced to its last frame, and validated against the artifact's `generator.physical_schema`: every `state_vars` variable and the mask present on `coordinate_order` dims; grid shape, spacing (within `1e-4` relative) and bounds matching the selected supported geometry's `grid` (legacy artifacts fall back to the top-level `grid`); a binary mask; and the geometry fingerprint — shape, fluid-cell count **and** `geometry_fingerprint(fluid)` (sha256 of the uint8 mask in `(z, y, x)`) — present in `supported_geometries`, so an unseen geometry is rejected rather than sampled blindly, including a relocation of the same obstacles, which matches on shape and cell count alone (initial scope is a validated supported geometry/grid; an artifact whose entries predate `mask_sha256` is refused and must be re-exported). Only the state variables and the mask are kept, so no stale template variable leaks into generated states; the fluid mask (`1 - blanking`) and, for an AE with SDF feature channels, its SDF features are computed once and cached. |
| **Mask polarity and units** | The schema's `geometry_mask_convention` must equal `MASK_CONVENTION` (`"blanking: 1 = obstacle; model fluid mask = 1 - blanking"`) *exactly* — the value `train_latent_generator.yaml` writes — and must name the `geometry_var`, so an artifact can never carry a polarity opposite to the `1 - blanking` the deployment applies. The schema's `units` must cover **every** state and parameter variable (the error lists the missing names), and the optional `expected_units` constructor kwarg / config key states the deployment's own convention: every variable listed there must match the artifact's unit, so a generator trained on `deg` cannot be driven with `rad`. |
| **Conditioning schema on the model** | After the strict `load_state_dict`, the loader calls `model.set_conditioning_schema(param_vars, history_dt_seconds)` from the artifact's `physical_schema`, and every `sample` call restates `param_names` / `history_dt_seconds` for the model to re-check (order-sensitive names, cadence within `1e-6` relative). `params_hist` is a bare `(B, Hp, P)` tensor, so nothing else would catch a reordered conditioning vector or a history saved at another cadence; supplying a claim to a model with **no** schema installed raises rather than passing silently. |
| **Current-first-knot conditioning** | `current_param_vector(params, member)` reads each member's **current** value of every `param_vars` entry in the saved order: the first knot (`isel(time=0)`) of a time-varying schedule, the scalar of a static one, `default_params` for a variable the params omit — else it raises naming the member and the variable; non-finite values raise. The physical rollout itself still uses the full parameter schedule. |
| **Constant history** | The cold start has no history, so `constant_history(values, hp)` repeats the current vector `Hp` times, `(Hp, P)` — the `constant_prehistory` convention of the training dataset (§35). This is the case the acceptance study must cover separately (§39). |
| **Per-member seeded noise / common random numbers** | Member `i`'s base noise `(D, Zl, Yl, Xl)` is drawn on CPU from its own `torch.Generator` seeded `_member_seed(seed, i) = seed * 1_000_003 + i` — a function of the configured seed and the **stable ensemble index** only, never of the batch position or composition. So member `i` sees the same latent noise across `sample_batch_size` settings and across ESMDA iterations, and a parameter update changes its sample *only* through the conditioning, keeping unrelated Monte Carlo noise out of the assimilation map. Distinct members get distinct noise; no member is ever reset to a shared draw. |
| **Regeneration on every cold forecast** | Nothing about a generated state is cached: every `generate(member_params, member_indices)` call samples afresh from the members' current parameters, in chunks of `sample_batch_size`, via `model.sample(params_hist, geometry, geom_features, initial_noise=noise, num_steps=self.num_sampling_steps)` (`num_sampling_steps` = the configured override, else the artifact's `generator.sampling.num_steps`; a `decode_spatial_mode` adds `decode_spatial_mode=<mode>`, §36, and is not passed otherwise; an unknown mode raises at construction (`validate_spatial_mode`) and the model's own check (`resolve_decode_mode`) when it loads, so `local_blend` on an AE not trained `local` raises before any sampling). The output is shape-checked, re-masked (obstacle cells zero is an invariant of the class), finite-checked and written onto a deep copy of the template as one canonical `(z, y, x)` snapshot per member. A generator failure raises with the member indices and their conditioning values — there is **no** CFD fallback. |
| **Single-member path** | `_get_template_and_initial_state(state=None)` with `spinup_source == "generative"` calls `generate([params], [member_index])` (`member_index` defaults to `None`, which falls back to member 0 — right for a genuine single-model run — and warns once per process that an ensemble caller must pass a stable index, since otherwise every member would share one noise draw), runs `_validate_generated_snapshot` (every `state_vars` channel on `(z, y, x)` at the surrogate's `(nz, ny, nx)` with its cell spacing — a generator/stepper mismatch fails here rather than inside the rollout), then continues through the normal `_to_regular_grid` / `_history_window` path, so single forward runs work too. An explicit `state` always takes the warm path. The geometry channel comes from the mask on the (generated) template, or — if the state carries none — from an explicit `stl_path`, voxelised as in every other mode; only the CFD-backend and non-zero-state fallbacks are forbidden here (they need the absent backend, or would infer obstacles from generated zeros) and raise. |
| **Ensemble path** | `run_ensemble(state=None)` takes `_generative_templates` before `_spinup_templates`: one `generate` call over all members with `member_indices = range(ensemble_size)`, in the parent process; each snapshot then takes the **warm** path (same canonicalisation and history handling as the single member) and the batched `rollout_batched` follows. The CFD spin-up ensemble is never constructed and `_last_failure_substitutions` is empty (nothing to resample). |
| **No CFD anywhere** | The constructor accepts `generative`; a config-node `spinup_forward_model` is left **un-instantiated** (`None`) so a generator needs no CFD executable, case dir or preprocessing; `dirs` raises `AttributeError` so the ensemble base falls back to its own `temp_dir`; `clone_for_member` shares the backend (none) and the `GenerativeSpinup` handle; `prepare_neural_surrogate` is a no-op (as for `training_data`). |
| **Diagnostics** | Setting `generator.diagnostics_dir` makes every `generate` call write its snapshots to `<diagnostics_dir>/call_<k>/member_<i>.nc` (`k` restarts at 0 whenever the directory changes). Write-only: nothing ever reads them back as an initial state. |

**Assimilation lifecycle.** Generation happens on every **cold** forward call
(`state=None`) and nowhere else, so in the first window every ESMDA iteration
and the final posterior forecast re-condition the initial state on the
current parameters, while later windows warm-start from the carried-forward
state and generate nothing; a supplied restart state also bypasses
generation. Two things the archived `run_esmda.py` did are not done by the
current DA scripts: it rejected joint-state smoothers (a Kalman-analysed
initial state and the regenerated cold start would compete for window 0 with
no reconciliation policy — use parameter-only smoothers), and it pointed
`diagnostics_dir` at the results dir when `save_diagnostics: true` (the key
is now ignored). `H > 1` steppers get the single generated frame repeated
(the repeat-seeding warning of §12).

Tests: [tests/neural_surrogates/test_generative_spinup.py](../tests/neural_surrogates/test_generative_spinup.py) —
an instrumented stub generator injected through `GenerativeSpinup._load_model`
(noise identical across batch sizes and calls, distinct per member, changed
params rerun the generator, static/default/missing params, first-knot
conditioning, canonical coords + zero obstacles, every template check), the
forward-model and ensemble cold/warm paths, a real ESMDA first window
asserting a generator call per cold forecast, the grid-built template and
`allow_unseen_geometry` (unseen masks/grids accepted, spacing still checked),
and a real trained (tiny)
`TadpoleLatentGenerator` artifact sampled through the whole path.

### 41. Limitations / deferred

- **Acceptance not yet run on real data.** Phases 1, 2 and 4 are implemented;
  the §39 statistical acceptance on a real corpus has not been performed, so
  `spinup_source: generative` is not yet validated for production assimilation.
- **Deployment histories are constant only.** Only the `Hp`-fold repeated
  current-parameter history is supported at deployment; an arbitrary supplied
  history must match `history_dt_seconds` and would need explicit resampling
  (nothing consumes one today).
- **Supported geometries only, by default.** The template geometry must be one
  of the train-split geometries (shape + fluid-cell fingerprint);
  `allow_unseen_geometry` lifts that (spacing must still match) for new
  geometries such as a city STL, but the generator's quality there has had no
  held-out geometry evaluation.
- **Parameter-inference only.** Joint-state smoothers are not reconciled with
  conditional regeneration (and the current DA scripts do not reject them,
  §40).
- **Noise policy.** Common random numbers across ESMDA iterations is the only
  policy; independent noise resampling across iterations is a separate future
  option.
- **Single-frame generation.** `H > 1` steppers get a repeated frame;
  state-history seed trajectories are deferred.
- **Full-snapshot training only.** `random_crop_size` is rejected; training a
  global latent generator on relocated crops needs its own assessment of
  coordinates, global correlations and conditioning.
- **Deterministic AE latents.** `latent_type` is pinned to `mode`; stochastic
  posterior targets are a separate experiment.
- **Attention memory.** Naive global attention is `B*heads*N*N`; the budget
  (`max_latent_tokens`) rejects over-large batches instead of replacing global
  attention with local windows. A separately validated memory-efficient backend
  is future work.
- **Deferred experiments** (plan 07 §6): latent caching after profiling, Heun,
  non-uniform flow-time sampling, classifier-free guidance, per-layer
  time/history conditioning, stochastic AE targets, random-crop generator
  training, state-history seed trajectories, faster encoder precision (after
  measuring representation/parity changes and recording it in the artifact).

### 42. File map

| Piece | File |
|---|---|
| `SnapshotHistoryDataset` / `snapshot_history_collate` | [datasets/snapshot_history.py](../libs/neural-surrogates/src/neural_surrogates/datasets/snapshot_history.py) |
| Latent cache (`prepare_latent_cache`, `LatentCacheDataset`) | [datasets/latent_cache.py](../libs/neural-surrogates/src/neural_surrogates/datasets/latent_cache.py) |
| Shared parameter-table reader (`load_param_table`) | [datasets/_params.py](../libs/neural-surrogates/src/neural_surrogates/datasets/_params.py) |
| `TadpoleLatentGenerator` / `LatentEncoding` | [architectures/tadpole_latent_flow.py](../libs/neural-surrogates/src/neural_surrogates/architectures/tadpole_latent_flow.py) |
| `AdaLNVelocityNet` (`velocity_conditioning: adaln`) | [architectures/latent_velocity_adaln.py](../libs/neural-surrogates/src/neural_surrogates/architectures/latent_velocity_adaln.py) |
| Shared spatial helpers (`encode_spatial` / `decode_spatial`) | [architectures/_tadpole_spatial.py](../libs/neural-surrogates/src/neural_surrogates/architectures/_tadpole_spatial.py) |
| `ParamConditionedSubnetwork` (the velocity net) | [architectures/tadpole_stepper.py](../libs/neural-surrogates/src/neural_surrogates/architectures/tadpole_stepper.py) |
| `LatentFlowMatchingTrainer` | [training/flow_matching.py](../libs/neural-surrogates/src/neural_surrogates/training/flow_matching.py) |
| `BaseTraining._prepare_snapshot_batch` | [training/base.py](../libs/neural-surrogates/src/neural_surrogates/training/base.py) |
| Training config | [configs/surrogate/train_latent_generator.yaml](../configs/surrogate/train_latent_generator.yaml) |
| Training script | [scripts/surrogate/train.py](../scripts/surrogate/train.py) (`task: latent_generator`) |
| Acceptance metrics (pure numpy) | [generator_evaluation.py](../libs/neural-surrogates/src/neural_surrogates/generator_evaluation.py) |
| Acceptance config | [configs/surrogate/eval.yaml](../configs/surrogate/eval.yaml) (block `latent_generator`) |
| Acceptance script | [scripts/surrogate/evaluate_latent_generator.py](../scripts/surrogate/evaluate_latent_generator.py) |
| Seed-ensemble evaluation and comparison | [evaluate_latent_generator_ensemble.py](../scripts/surrogate/evaluate_latent_generator_ensemble.py), [compare_latent_generator_ensembles.py](../scripts/surrogate/compare_latent_generator_ensembles.py) (blocks `latent_generator_ensemble`, `latent_generator_ensemble_compare`) |
| Shared eval helpers (`load_latent_generator`, `generator_samples`, `ae_reconstruct`, `encoded_latent_moments`) | [scripts/utils/eval_common.py](../scripts/utils/eval_common.py) |
| `GenerativeSpinup` (deploy loader/sampler) | [generative_spinup.py](../libs/neural-surrogates/src/neural_surrogates/generative_spinup.py) |
| Forward-model / ensemble integration | [forward_model.py](../libs/neural-surrogates/src/neural_surrogates/forward_model.py), [ensemble_forward_model.py](../libs/neural-surrogates/src/neural_surrogates/ensemble_forward_model.py) |
| Deploy config block | [configs/model/neural_surrogate.yaml](../configs/model/neural_surrogate.yaml) (`forward_model.generative_spinup`) |
| `prepare_neural_surrogate` | [src/pyurbanair/config/hydra_helpers.py](../src/pyurbanair/config/hydra_helpers.py) |
| Plan | [07_latent_flow_matching_spinup.md](plans/implemented/neural_surrogates/07_latent_flow_matching_spinup.md) |
| Tests | [test_snapshot_history_dataset.py](../tests/neural_surrogates/test_snapshot_history_dataset.py), [test_tadpole_latent_flow.py](../tests/neural_surrogates/test_tadpole_latent_flow.py), [test_latent_generator_training.py](../tests/neural_surrogates/test_latent_generator_training.py), [test_latent_generator_evaluation.py](../tests/neural_surrogates/test_latent_generator_evaluation.py), [test_generative_spinup.py](../tests/neural_surrogates/test_generative_spinup.py), [test_latent_cache.py](../tests/neural_surrogates/test_latent_cache.py), shared fixtures [_latent_generator_fixtures.py](../tests/neural_surrogates/_latent_generator_fixtures.py) |
