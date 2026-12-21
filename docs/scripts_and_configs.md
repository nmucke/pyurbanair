# pyurbanair — Scripts and Configuration Reference

Reference for [`configs/`](../configs/) (Hydra configs),
[`scripts/`](../scripts/) (executable entry points) and
[`workflows/`](../workflows/) (run + post-processing chains). Every config key
and the common overrides are in [`configs/README.md`](../configs/README.md),
the single reference for keys; the design record and the old -> new mapping
are in [`config_setup_spec.md`](plans/implemented/config_setup_spec.md). Every
script's module docstring documents its usage and outputs; read it before
changing a script.

The previous setup (`conf/`, `scripts/esmda/`, `scripts/filtering/`,
`scripts/neural_surrogate/`, ...) is archived under `archive/` and documented in
[`archive/scripts_and_configs_archived_setup.md`](archive/scripts_and_configs_archived_setup.md).

---

## Quick lookup

| You want to… | Go to |
|---|---|
| Run a forward simulation | `python scripts/run_forward.py model=pylbm ...` (§2.1) |
| Run ESMDA | `python scripts/run_smoother.py ...`, variant `'smoothing.smoother=${smoother.<name>}'` |
| Run a sequential filter (EnKF) | `python scripts/run_filtering.py ...`, `filtering.mode=state\|parameter\|joint` |
| Run the hybrid (ESMDA params + filter state) | `python scripts/run_hybrid.py ...` |
| Run the surrogate on a new geometry | `bash workflows/surrogate_forward_workflow.sh geometry.stl_path=... domain.nx=... 'domain.bounds=...'` (§2.4) |
| Run + metrics + figures in one go | `bash workflows/assimilation_workflow.sh <smoother\|filtering\|hybrid> ...`, `bash workflows/forward_workflow.sh ...` (§2.4) |
| Add a new experiment (domain/sensors/geometry) | [`configs/case/`](../configs/case/) — one YAML per case; inputs in [`geometries/`](../geometries/README.md) |
| Switch CFD backend | `model=...` (forward) or `model@truth_model=... model@assim_model=...` (assimilation) |
| Change a setting (run size, DA components, observations, paths) | every key and the common overrides: [`configs/README.md`](../configs/README.md) |
| Use a saved truth | `assimilation.truth_dir=<forward run dir>` (+ `assimilation.truth_start_time`) |
| Score a noise floor | `assimilation.replica_dir=<forward run dir>`: the truth rerun with another turbulence seed (see below) |
| Generate surrogate training data | `python scripts/surrogate/generate_data.py` (§2.3) |
| Train / fine-tune a surrogate | `python scripts/surrogate/train.py --config-name surrogate/<config>` |
| Evaluate a surrogate | `python scripts/surrogate/evaluate_{stepper,autoencoder,latent_generator,latent_generator_ensemble}.py` |
| Compare several trained surrogates | `bash workflows/compare_surrogates.sh 'models=[dirA,dirB]'` (§2.4) |
| Compare CFD backends on one case | `bash workflows/compare_models.sh 'models=[pyudales,pypalm]' replicas=2` (§2.3c) |
| Run the scripts with tiny test configs | `--config-dir tests/configs +test=forward` (see [`tests/README.md`](../tests/README.md)) |

---

## Part 1 — `configs/`: Hydra configuration tree

```
configs/
  forward.yaml            # entry point: scripts/run_forward.py
  model_comparison.yaml   # entry point: scripts/comparison/ (forward.yaml + models)
  assimilation.yaml       # entry point: run_smoother.py, run_filtering.py, run_hybrid.py
  common.yaml             # run, paths (per machine), ensemble budget, Hydra run dir
  case/                   # xie_and_castro (default), xie_and_castro_periodic, barcelona
  model/                  # pylbm, pyudales, pypalm, neural_surrogate,
                          #   neural_surrogate_generative
  params/                 # static, dynamic, dynamic_sine, dynamic_cosine,
                          #   static_truth, dynamic_truth, surrogate_training_data
  assimilation_settings/  # smoother, analysis, localization, state_reduction, inflation
  surrogate/              # generate_data, train_*, finetune_*, eval,
                          #   training (shared defaults), architectures
  latent_generator_architecture/  # train_latent_generator's velocity net, one file each
```

### 1.1 Entry points and `common.yaml`

- **`forward.yaml`** — `common` + `case` + `params` + `model`, plus the
  `forward` block.
- **`assimilation.yaml`** — `common` + `case` + `model@truth_model` +
  `model@assim_model` + `params@truth_params` + `params@prior_params` + all of
  `assimilation_settings/`, plus the DA blocks. Each DA script reads the blocks
  it needs and appends its workflow name (`smoother`, `filtering`, `hybrid`) to
  `paths.results_dir`.
- **`model_comparison.yaml`** — `forward.yaml` (with `params: static_truth`)
  plus the backends to compare (`models`), per-label `overrides`, `replicas`,
  `seed`, `replica_seed`, `discard_time` and the `metrics` / `figures` blocks
  of `scripts/comparison/`. Its `model` group is unused. `paths.results_dir`
  is the run dir.
- **`comparison.yaml`** — `common`, plus the models to compare, the split,
  and the `metrics` and `figures` blocks of `scripts/surrogate_comparison/`.
  `paths.results_dir` is the run dir.
- **`common.yaml`** — `paths` (per-machine scratch), the one `ensemble` budget,
  Hydra's run dir and the `flow` setup the LES backends share (boundary
  condition, outflow buffer, inflow profile, nudging, inlet turbulence; cases
  override it, see [pypalm §8](pypalm.md#cross-model-parity-with-pyudales)).

Every key of these blocks, and the common overrides, are listed in
[`configs/README.md`](../configs/README.md).

### 1.2 `case/`

A case is self-contained (`# @package _global_`): `case_name`, `domain`
(`nx/ny/nz`, `bounds`), `geometry` (`case_dir`, the case's
[geometries/](../geometries/) folder, and `stl_path` inside it), `obs`
(assimilation sensors `x/y/z_points`, held-out `validation_*_points`, `states`) and `time` (`simulation_time` per window,
`output_frequency`, `spinup_time`, `seconds_per_knot`). Keep `nx`/`ny` even
(PALM's FFT pressure solver rejects odd cyclic dimensions). Add a case by
copying one and adjusting.
Every sensor must read fluid cells that touch no wall or roof, at the case grid
and at 1 m, with the held-out ones at least 4 m from the assimilated ones;
`test_case_sensors_are_clear_of_the_buildings` in `tests/scripts/test_configs.py`
checks this for the Xie & Castro cases. Their layout (18 assimilated points at
z = 2, 8 and 20 m over the whole array plus the approach flow, 10 held out at
2-26 m) and its reasoning are in the comments of `configs/case/xie_and_castro.yaml`.

### 1.3 `model/`

Each file wires one backend: `name`, `solver_name` (the observation grid
convention), `forward_model`, `prepare`, `ensemble_model` (which reads the
`ensemble` budget). Assimilation mounts the group twice
(`model@truth_model=... model@assim_model=...`); different backends give
genuine model error.

| File | Backend | Notable fields |
|---|---|---|
| `pylbm.yaml` | Lattice Boltzmann | `cuda`, `ncpu` (OpenMP threads; CPU build only), `verbose`, `profile_config`, `boundary_condition`, `inlet_turbulence` |
| `pyudales.yaml` | uDALES (staggered grid) | `ncpu` (must divide `domain.nx` plus the outflow buffer), `nudging_config`, `instability_check` (dt watchdog), `precomputed_geom_dir`, `closure`, `model_discrepancy` (§1.7); boundary condition, buffer, profile, nudging, inlet turbulence and `roughness_length` from `flow` |
| `pypalm.yaml` | PALM | `ncpu` (must divide `domain.nx` plus the outflow buffer), `outflow_damping`, `random_seed`; boundary condition, buffer, profile, nudging, inlet turbulence and `roughness_length` from `flow` |
| `neural_surrogate.yaml` | learned stepper | `model_dir` (a `scripts/surrogate/train.py` output), `spinup_source` (`forward_model \| training_data \| generative \| cold_start`), `spinup_forward_model`, `generative_spinup`, `default_params`; `solver_name: pylbm` |
| `neural_surrogate_generative.yaml` | learned stepper on any geometry | `neural_surrogate` plus `stepper_dir` and `generator_dir` (the two model dirs), `spinup_source: generative` with `decode_spatial_mode: local_blend` and no template (`allow_unseen_geometry`; the mask comes from `geometry.stl_path`), and the stepper's trained 4 m / 5 s grid; run by `surrogate_forward_workflow.sh` |

### 1.4 `params/`

Standalone `_target_` samplers. Mounted once for forward runs (`params=...`)
and twice for assimilation (`params@truth_params=... params@prior_params=...`),
so truth and prior stay separate (no inverse crime).

| File | Sampler | Use |
|---|---|---|
| `static.yaml` | `ParameterSampler` | static prior |
| `dynamic.yaml` | `AR2RelaxationModel` | time-varying AR(2) prior relaxing to an external mean/std |
| `static_truth.yaml` | `ParameterSampler` | static truth |
| `dynamic_truth.yaml` | `AR2RelaxationModel` | time-varying truth |
| `dynamic_sine.yaml`, `dynamic_cosine.yaml` | `HarmonicParameterModel` | smooth time-varying truths (the assimilation default truth is `dynamic_sine`) |
| `surrogate_training_data.yaml` | `UniformExternalAR2Sampler` | inflow trajectories for `generate_data.py` |

Time-varying samplers take a value every `time.seconds_per_knot` seconds.

`static.yaml` and `static_truth.yaml` carry a commented-out `roughness_length`
(wall z0, m; uDALES and PALM only). Uncomment it to sample or prescribe z0, and
add it to `assimilation.params_to_estimate` to estimate it; otherwise the model
configs apply `flow.roughness_length` (null keeps the case templates' own z0).
The prior is a `LogNormal` (`median` in m, dimensionless `log_std`, optional
`min`/`max` that truncate the draws), so the DA updates log(z0) and members
always get z0 > 0. With both `min` and `max` (the block sets 0.005 and 0.3 m) the
update is also bounded: no member ever leaves (min, max)
([data_assimilation.md §1](data_assimilation.md)). Keep `max` below the grid's
wall-distance limit (uDALES reconstructs at e·z0 from the wall: ≲ 0.3 m on the
2 m xie_and_castro grid). Override e.g.
`prior_params.parameters.roughness_length.max=0.2`. For uDALES the same files
carry commented `roughness_length_wall` / `roughness_length_ground` blocks:
both together replace `roughness_length` (walls vs ground and roofs,
[pyudales.md](pyudales.md) "Roughness"); `check_config` rejects a mix, one
alone, or the pair with a PALM model. With PALM, drop
`sgs_constant` from the prior when estimating z0 (the two raise together,
[pypalm.md](pypalm.md) "Roughness").

### 1.5 `assimilation_settings/`

Each file is mounted at the top level and holds every option of one component
(`smoother`, `analysis`, `localization`, `state_reduction`, `inflation`,
`adaptive_error`, and `field_analysis_settings`); the
`smoothing` / `filtering` slots and `field_analysis` point at one by interpolation. The options and
their slots are listed in [`configs/README.md`](../configs/README.md#keys); the
classes behind them in [data_assimilation.md](data_assimilation.md).

### 1.6 Config checks

`scripts/utils/inconsistency_check.py::check_config(cfg, workflow)` runs first in
every `run_*.py` and reports every problem at once. Among others it enforces:
a time-varying prior pairs with `smoother.dynamic` / `state_and_dynamic` and a
static one with the others; the smoother needs truth and prior both static or
both time-varying; filtering needs a static prior; the hybrid's smoother is
parameter-only and its filter mode `state` or `joint`; localization and state
reduction are exclusive; distance localization in the smoother needs a
state-bearing smoother; LETKF needs a localization and ETKF forbids one;
parameter-updating filter modes need inflation or a parameter evolution;
`assimilate_every_n_step` divides the frames per window;
`hybrid.likelihood_allocation=shared_budget` needs `filtering.beta > 1`, no
aggregation and `assimilate_every_n_step=1`; `params_to_estimate` names only
prior parameters; `observation.adaptive_error` is smoother-only;
`observation.types` is a non-empty list of `raw`, `bins`, `tke`, `stress`,
`spectral` without both `raw` and `bins`, and its statistics (`tke`,
`stress`, `spectral`) are smoother-only (the filter and the hybrid's filter
assimilate frame by frame); `stress` needs two or three `obs.states`;
`field_analysis` is smoother-only, excludes
`final_time_smoothing` and sets `localization_radius` and `localization_time`
together (it warns that its `R` treats frames as independent, and that the
adaptive error's inflation does not reach it); and the SGS-discrepancy rules of
§1.7.

A localized state-bearing smoother is also checked for memory. Its update
holds an `(N_aug, N_d, N_d)` float32 array; `N_aug` is estimated as
`3·nx·ny·nz` (a lower bound). `check_config` refuses the run when the estimate
exceeds the machine's physical memory and warns above half of it. The fix is
`smoothing.state_reduction` instead of a localization, a larger
`observation.aggregation.interval_seconds`, or fewer sensors.

### 1.7 uDALES model discrepancy

`configs/model/pyudales.yaml` has an optional `forward_model.model_discrepancy`
block (height band, regularization, log cap) that needs the Vreman closure.
Its coefficients are static parameter fields `sgs_bias_b0/b1/b2` (default zero)
set in the `params/` files (commented examples in `dynamic.yaml` and
`dynamic_sine.yaml`; set in `dynamic_truth.yaml`). Estimate them by naming them in
`assimilation.params_to_estimate`. The config checks require them to be static
parameters; with discrepancy the smoother must be parameter-only and match the
prior, the hybrid needs `filtering.mode=state` and
`ensemble.failure.policy=raise`, and a filter estimating them needs
`filtering.parameter_evolution=null`. The physics and checkpoint contract are
in [pyudales §4.1](pyudales.md#41-strainrotation-discrepancy). (The old
`experiment/*/sgs_bias_small` recipes are archived in `archive/conf/experiment/`.)

### 1.8 `surrogate/`

Run with `--config-name surrogate/<name>` (the `@package` convention and
example overrides are in [`configs/README.md`](../configs/README.md#neural-surrogates)).

| File | Script | Purpose |
|---|---|---|
| `generate_data.yaml` | `scripts/surrogate/generate_data.py` | training data; `data.geometry.mode: fixed \| random`, `data.sharding`, its own `time.*` |
| `training.yaml` | — | shared `trainer`, `optimizer`, `batch_sampler`, `dataloader`, `dataset`, `loss` |
| `architectures.yaml` | — | every stepper architecture, `<family>_<size>` (`p3d`, `unet_convnext`, `upt`) |
| `train_stepper.yaml` | `train.py` | next-step stepper; `'architecture=${architectures.<name>}'` |
| `train_autoencoder.yaml` | `train.py` | field autoencoder (Tadpole); optional `prechunk` re-chunked data copy |
| `train_latent_generator.yaml` | `train.py` | flow-matching latent initial-field generator; optional precomputed `latent_cache` |
| `../latent_generator_architecture/` | — | top-level group of `train_latent_generator.yaml`: one velocity net per file, each with its own default `name` (`latent_generator_architecture=compact_wide_head`; default `compact_h512`; options in [neural_surrogates.md](neural_surrogates.md) §38) |
| `train_dft.yaml` | `train.py` | pretrained autoencoder -> stepper (DFT); optional whole-frame `prechunk` copy |
| `finetune_stepper.yaml` | `train.py` | fine-tune a pretrained stepper, `method: full \| lora` |
| `continue_dft.yaml` | `train.py` | continue a trained DFT (`pretrained_dir`) with fresh LoRA adapters, e.g. with `trainer.rollout_loss: sum` |
| `finetune_latent_generator.yaml` | `train.py` | fine-tune a trained latent generator (`pretrained_dir`) on new data, `method: full \| lora` |
| `eval.yaml` | `evaluate_*.py`, `compare_autoencoders.py`, `compare_latent_generator_ensembles.py` | blocks `stepper` (one or several `models`), `autoencoder`, `autoencoder_compare`, `latent_generator`, `latent_generator_ensemble`, `latent_generator_ensemble_compare` |

Each training config loads `training.yaml` and overrides only what differs.
Weights go to `<paths.weights_dir>/<name>/`, data to
`<paths.training_data_dir>/<model>_<geometry>/`.

---

## Part 2 — `scripts/` and `workflows/`

### Standard script shape

Hydra scripts expose `def run(cfg)` plus a thin `@hydra.main` wrapper
(`config_path="../configs"`), so tests call `run(cfg)` on a composed config.
`run` calls `check_config` first and writes under `cfg.paths.results_dir`
(saving the composed `config.yaml` there). Post-processing scripts are plain
CLIs that take a finished run dir. Shared helpers (truth, observation pieces,
ensemble model, I/O) live in `scripts/utils/helper_functions.py`; each script keeps
its own workflow logic.

### 2.1 Run scripts

| Script | Config | Writes |
|---|---|---|
| `run_forward.py` | `forward.yaml` | `<results_dir>/`: `config.yaml`, `state.nc` (all windows; `ensemble` dim for ensembles), `params.nc` |
| `run_smoother.py` | `assimilation.yaml` (`assimilation`, `observation`, `smoothing`) | `<results_dir>/smoother/` |
| `run_filtering.py` | `assimilation.yaml` (`assimilation`, `observation`, `filtering`) | `<results_dir>/filtering/` |
| `run_hybrid.py` | `assimilation.yaml` (+ `smoothing`, `hybrid`) | `<results_dir>/hybrid/` |
| `run_field_analysis.py` | `assimilation.yaml` (`field_analysis`; the rest from the run's `config.yaml`) | `<results_dir>/smoother/`: corrected `window_{w}_posterior_state.nc` of a finished smoother run |

With `field_analysis` set ([data_assimilation.md §5a](data_assimilation.md)),
`run_smoother.py` corrects each window's posterior frames and also writes
`window_{w}_field_obs.nc`: the raw frames (`obs`, `obs_clean`), `obs_var`,
per-frame `pred_obs` of the uncorrected forecast, frame times, `obs_x/y/z`,
`obs_component`, `member_mask` and `innovation_lag1`. With
`field_analysis.keep_forecast` it keeps the frames as the model wrote them in
`window_{w}_posterior_forecast_state.nc`.

`run_field_analysis.py` does the same on a finished run, with no model run. Pass
the run's overrides so it finds the run dir. It always starts from the frames as
the model wrote them, so it can be repeated with other settings and never
corrects twice: `_posterior_forecast_state.nc`, else a run's uncorrected
`_posterior_state.nc`, which it hard-links there (it always keeps them), so a
failed call leaves every posterior in place and can be repeated. It refuses a
run that corrected its frames without `keep_forecast`. For a run without
`field_analysis` it draws the raw frames again from the truth and the run's seed
and checks them against the saved `window_{w}_obs.nc`. The settings it used are
`field_analysis_settings` in `run_info.yaml`; `config.yaml` stays the run's. A
new `run_smoother.py` run in the same dir clears the old `_field_obs.nc` and
`_posterior_forecast_state.nc`. `bash
workflows/assimilation_workflow.sh field_analysis <overrides>` runs it and scores
the run again.

The forward run covers 1 + `forward.rollout_steps` windows of
`time.simulation_time`, each starting from the previous window's last state.
Its `state.nc` + `params.nc` are what `assimilation.truth_dir` loads.

`assimilation.replica_dir` (default null) names a second such run: the truth
configuration with only the turbulence seed changed, covering the same horizon
(`params=<truth params>`, `time.simulation_time=num_windows·simulation_time`).
It is read like `truth_dir`, from `truth_start_time` on; `check_config` checks
that its `state.nc` reaches the horizon's end. `compute_metrics.py` scores it
as a one-member prediction under `replica`: the best score a perfect model can
reach against one turbulent realisation. For an existing run dir, pass it on
the command line, `python scripts/compute_metrics.py <run dir>
assimilation.replica_dir=<replica run dir>` (any `key=value` after the run dir
overrides its `config.yaml`), then rerun `visualize_assimilation.py`. The seed
to change:

- uDALES: `model.forward_model.inlet_turbulence.seed` (null derives it from
  the experiment name, so a rerun under the same name repeats the truth's
  turbulence; set an integer). With `per_member_irandom: true`, the cold-start
  `&RUN irandom` is also derived from the experiment name.
- PALM: `model.forward_model.random_seed` (null leaves PALM's default
  `ensemble_member_nr = 0`; set an integer in `[0, 2000]` other than the
  truth's). It seeds the initial kick and the random inflow disturbances, and
  is mixed into the digital-filter inflow seed (or set
  `inlet_turbulence.seed`); see [pypalm.md](pypalm.md) §7-8.
- A time-varying truth: the same sampler seed and horizon must reproduce the
  truth's parameter trajectory.

All DA run dirs share one layout: `config.yaml`, `run_info.yaml`,
`true_state.nc` (inline truth), `true_params.nc` and
`windows/window_{w}_{prior,posterior}_{params,state}.nc` plus
`window_{w}_obs.nc`. The smoother assimilates each window's observations with
`smoothing.num_steps` ESMDA steps and starts the next window from the
posterior. `observation.types` picks what it assimilates of each window's
sensor series: `raw` frames, `bins` (interval means, the default), and the
turbulence statistics `tke`, `stress` (the covariances between components;
`u'w'` needs `w` in `obs.states`) and `spectral`, stacked in that order with
a block-diagonal R ([data_assimilation.md](data_assimilation.md) §2). The
observed statistics are taken from the noisy series as they are and the
instrument noise's variance is added to the predicted tke, stress and
spectra (so
`obs_clean`, from the clean series, lacks that bias); `window_{w}_obs.nc`
then labels each entry in `obs_block`, and compute_metrics.py scores the RMSE, chi² and Desroziers on the
`raw`/`bins` entries only, O_N on all and per block. `assimilation.save_states` picks the smoother's state files, the
same in memory and on disk: `posterior` (default), `prior` (+
`window_{w}_prior_state.nc`) or `all` (+ `window_{w}_step_{i}_state.nc` for
every intermediate ESMDA step). The filter forecasts
`assimilation.assimilate_every_n_step` frames, then assimilates the last one;
windows only chunk the run. The hybrid runs the
smoother for the parameters, then the filter over the same observations for the
state (`window_{w}_filter_obs.nc`, and `window_{w}_filter_params.nc` in
`mode=joint`). See each script's docstring for the exact files.

### 2.2 Post-processing

| Script | Input | Writes |
|---|---|---|
| `compute_metrics.py <run dir> [key=value ...]` | a DA run dir (+ config overrides) | `metrics.yaml`: the scores are the statistics (field statistics and canopy profiles, per-window sensor statistics, sensor value distributions, spanwise spectra), each per source (posterior, prior, forecast, `replica` with `assimilation.replica_dir`); plus parameter RMSE/CRPS (+ prior and reduction, per window), parameter correlations, SGS health (with model discrepancy), the instantaneous sensor RMSE, energy score, ACC and spread–skill (sanity checks), climatology baseline, observation-space fit and Desroziers per stage; `diagnostics.nc`: the arrays the figures read |
| `visualize_assimilation.py <run dir>` | a DA run dir (run `compute_metrics.py` first for the figures from `diagnostics.nc` and `metrics.yaml`) | `figures/`: parameter evolution, parameter pairs, canopy profiles, sensor distributions, spectra, animation, final state, mean/TKE slices, station profiles, sensor time series, TKE evolution, rank histogram |
| `visualize_forward.py <run dir>` | a forward run dir | `figures/`: field snapshot, animation, parameters (with inlet-recovered angle/speed) |

Both read window files one member at a time, so multi-GB runs fit in memory.

### 2.3 Neural-surrogate scripts (`scripts/surrogate/`)

| Script | Config | Does |
|---|---|---|
| `generate_data.py` | `surrogate/generate_data` | one simulation per sample on the case geometry or random STL layouts; resumable, shardable; writes `state/` and `param/` `{train,val,test}/sample_XXXX.nc` |
| `train.py` | `--config-name surrogate/<train_*\|finetune_stepper>` | builds datasets + model for the config's `task` (`scripts/utils/tasks.py`: `stepper`, `autoencoder`, `latent_generator`, `dft`, `finetune_stepper`), then fits |
| `evaluate_stepper.py` | `surrogate/eval` block `stepper` (+ top-level `inlet_turbulence`, `periodic_y`, and `model_defaults`: both on, inlet turbulence in `mode: replace`, for DFT models) | rolls one or several steppers out on test trajectories; metrics + figures |
| `evaluate_autoencoder.py` | `surrogate/eval` block `autoencoder` | reconstruction metrics + figures |
| `compare_autoencoders.py` | `surrogate/eval` block `autoencoder_compare` | the same metrics and figures for several autoencoders on the same snapshots: `metrics.csv` (one row per model), overlaid figures |
| `evaluate_latent_generator.py` | `surrogate/eval` block `latent_generator` | generated-field statistics vs real fields |
| `evaluate_latent_generator_ensemble.py` | `surrogate/eval` block `latent_generator_ensemble` | generated ensembles vs a solver seed ensemble, per geometry, with noise floors |
| `compare_latent_generator_ensembles.py` | `surrogate/eval` block `latent_generator_ensemble_compare` | cross-model table, figures and paired differences of those outputs (CPU) |

`scripts/utils/eval_common.py` holds the loading and slice-figure helpers shared by the
evaluation scripts and `scripts/surrogate_comparison/`. See [neural_surrogates.md](neural_surrogates.md) for the
library side.

### 2.3b Surrogate comparison (`scripts/surrogate_comparison/`)

Compares several trained steppers (ours and the published baselines) on the
same trajectories, the same start frame and fluid cells only, against
persistence. Run them through `workflows/compare_surrogates.sh`. Each module
docstring lists every metric and figure.

| Script | Input | Output |
|---|---|---|
| `run_models.py` | `configs/comparison.yaml`: `models`, `split`, `sample_indices`, `max_steps`, `inlet_turbulence` (uDALES inlet forcing added to every predicted frame, or with `apply: input` only to the frame fed back; `mode: replace` puts it in place of the model's own fluctuations about its y-mean (keeping its y-mean), blending back to the model's field over `ramp_width` columns; off by default; [neural_surrogates.md](neural_surrogates.md) §11), `periodic_y` (circular y padding at inference for y-periodic domains, off by default; recorded in `models.yaml` and the rollouts' attrs; §11). Both apply to every model, overridden per architecture by `model_defaults` (by default every DFT runs with `periodic_y: true` and inlet turbulence in `mode: replace`; `model_defaults=null` drops that); a `models` entry `{dir: <folder>, label: <name>, inlet_turbulence: {...}, periodic_y: ...}` overrides them for that model only (`label` names its rollouts; one folder may be listed twice with different labels) | the run dir: `config.yaml`, `models.yaml` (history length, parameter count, inference s/step), `rollouts/<model>/sample_NNNN.nc` |
| `compute_metrics.py <run dir> [key=value ...]` | the run dir; the truth is read from the corpus again | `metrics.yaml` (scalars per source, mean and per sample, and the reference scales) and `metrics.nc` (curves against lead time, spectra, PDFs, profiles) |
| `visualize_comparison.py <run dir> [key=value ...]` | the run dir (run `compute_metrics.py` first) | the paper figures, PDF and PNG: error growth, ACC, vorticity, TKE / divergence / integral length, pedestrian level, spectra and their ratio map, fluctuation PDFs, profiles, station profiles, horizontal and vertical slices, window statistics, window TKE at `figures.tke_heights` (in units of H); `animation_speed.mp4` and one `animation_tke_z<h>H.mp4` per height |
| `make_tables.py <run dir> [key=value ...]` | the run dir (run `compute_metrics.py` first) | `table_{accuracy,physics,cost}.tex` (booktabs, best model in bold, ready to `\input`) and `.csv` |

Each metric is one function in `scripts/utils/surrogate_metrics.py`, unit-tested
on analytic fields in `tests/scripts/test_surrogate_metrics.py`; the module
docstrings define every output. `compute_metrics.py` also copies
`metrics_reference.pdf` (every metric's definition, prebuilt from
`scripts/surrogate_comparison/metrics_reference.tex`) into every run dir: when a
metric changes, edit the .tex and rebuild the PDF with `pdflatex` (twice). The metrics are on fluid cells and
dimensionless per trajectory before they are averaged over trajectories (the
inflow differs per trajectory): velocities by `u_ref` (the truth's mean u at
the canopy-top level, the lowest level without buildings), lengths by the mean
building height `H`, lead time by the truth's integral time scale `T`.
- **accuracy against lead time:** RMSE and the anomaly correlation (ACC), pooled
  and per component, at the pedestrian level (`metrics.pedestrian_level`), the
  vorticity RMSE, and the ACC horizon (first lead below
  `metrics.acc_threshold`); the tables average them over `t <= h T` for each
  of `metrics.horizons`;
- **physics against lead time:** the fluid-mean resolved TKE, the RMS
  divergence (the truth's own as the reference: the stencil is not the
  solver's), the spanwise integral length, and the spanwise spectrum of u' and
  w' at the canopy-top level (dB ratio to the truth, per band and as a map over
  wavenumber and lead time);
- **statistics over the rollout:** RMSE of the time-mean u and TKE fields and of
  the mean u, TKE and -<u'w'> profiles, the Wasserstein distance of the
  fluctuations, fluctuation PDFs at `metrics.snapshot_leads`;
- **cost:** parameters, inference time per step and, with
  `metrics.solver_seconds_per_step`, the speedup over the solver.

`display_names` sets the model names in the figures and tables (e.g.
`'display_names={dft_s: Ours}'`); models keep the order of `models`.
Keys missing from an older run dir's `config.yaml` come from
`configs/comparison.yaml`; rerun `compute_metrics.py` on a run dir scored before
the current `metrics.nc` layout.

**Caveats.** Per-lead fluctuations (ACC, spectra, integral length, PDFs) are
about the truth's time mean over the rollout window, the same for every
source; the TKE curve, profiles and statistics use each source's own mean.
Both depend on the window's length. `truth_halves` in `metrics.yaml` (the
truth's first half of the window against its second half) is not a noise
floor when the inflow varies in time: the models share that forcing and can
beat it. The ACC horizon counts a trajectory that never drops below the
threshold at the window's end (`acc_horizon_censored`: the fraction that never
do; the table then marks the mean as a lower bound). `seconds_per_step` is measured on
`device`: time the models on the GPU (the `cuda` environment) for the cost
table. On `pyudales_idealized` every trajectory replays one inlet-turbulence
realization, so a model can score a long ACC horizon by memorizing it.

### 2.3c Forward-model comparison (`scripts/comparison/`)

Runs several CFD backends (pylbm, pyudales, pypalm) on the same case,
parameters, time and boundary condition, and measures how far they are apart
against each model's own realisation noise: there is no truth. Run them
through `workflows/compare_models.sh`; each module docstring lists every
output.

| Script | Input | Output |
|---|---|---|
| `run_models.py` | `configs/model_comparison.yaml` | the run dir: `config.yaml`, `models.yaml` (overrides, seed, wall time per replica), `runs/<label>/replica_<r>/` (`run_forward.py`'s output), `fields/<label>/replica_<r>.nc` (cell-centred u, v, w on the case grid, building cells NaN, the shared `fluid` mask, sensor series) |
| `compute_metrics.py <run dir> [key=value ...]` | the run dir | `metrics.csv` / `metrics.json` (one row per metric, quantity, region and model pair), `metrics.nc`, `summary.md` |
| `visualize_comparison.py <run dir> [key=value ...]` | the run dir (run `compute_metrics.py` first) | profiles, \|U\| and TKE slices with pair differences, sensor series and spectra, the difference/noise bar chart |

Each model runs `run_forward.run` on the shared config with its own `model`
group, then its backend's `replica_seed` keys for replica `r` (seed
`seed + r`), then `overrides.<label>` (any key, e.g.
`+overrides.pypalm.model.forward_model.boundary_condition=inflow_outflow`).
uDALES replicas change the inlet-turbulence seed and the cold-start
`irandom` (through the experiment name); PALM replicas change `random_seed`
with its cold-start kick on; pylbm seeds itself from the clock. Two labels
can run one backend: `'models=[smag:pyudales,vreman:pyudales]'`.

The metrics, for every pair over all replica combinations and for each model
against itself over its replica pairs (the noise floor): RMSE and bias of the
time-mean u, v, w, |U|, TKE and resolved stresses on the fluid cells, overall
and per height band (`metrics.height_bands`, fractions of the canopy height);
RMSE of the horizontally averaged profiles; at the case's sensors the window
mean and std, the Wasserstein-2 distance of the values and the log-spectral
distance of the frequency spectra. The ratio divides a pair's distance by
`sqrt((noise_a² + noise_b²)/2)`: about 1 when the models differ by
realisation noise only. It needs `replicas >= 2`.

### 2.4 Workflows

`workflows/*.sh` chain a run with its post-processing on the same run dir.
Hydra overrides go to the run script; the post-processing reads the dir it
wrote.

| Workflow | Args | Runs |
|---|---|---|
| `forward_workflow.sh` | `[overrides...]` | `run_forward.py`, then `visualize_forward.py <paths.results_dir>` and the HTML viewer with its 3D view, `python -m visualization <paths.results_dir> <paths.results_dir>/viewer` in the `rendering` env ([visualization.md](visualization.md)) |
| `surrogate_forward_workflow.sh` | `[overrides...]` | `forward_workflow.sh` with `model=neural_surrogate_generative time.output_frequency=5.0` first: the time stepper `model.stepper_dir`, cold-started by the latent generator `model.generator_dir` (decoded with `local_blend`) on `geometry.stl_path`, cropped by the `domain` bounds at 4 m spacing |
| `assimilation_workflow.sh` | `<smoother\|filtering\|hybrid> [overrides...]` | `run_<method>.py`, then `compute_metrics.py` and `visualize_assimilation.py` on `<paths.results_dir>/<method>` |
| `compare_surrogates.sh` | `'models=[...]' [overrides...]` | `surrogate_comparison/run_models.py`, then `surrogate_comparison/compute_metrics.py`, `surrogate_comparison/visualize_comparison.py` and `surrogate_comparison/make_tables.py` on `<paths.results_dir>` (§2.3b) |
| `compare_models.sh` | `[overrides...]` | `comparison/run_models.py`, then `comparison/compute_metrics.py` and `comparison/visualize_comparison.py` on `<paths.results_dir>` (§2.3c) |

```bash
bash workflows/forward_workflow.sh model=pylbm params=static_truth
bash workflows/surrogate_forward_workflow.sh case=barcelona
bash workflows/assimilation_workflow.sh filtering 'filtering.analysis=${analysis.letkf}'
bash workflows/compare_surrogates.sh 'models=[model_weights/local_fno_realistic,model_weights/dft_s_realistic]' max_steps=50
bash workflows/compare_models.sh 'models=[pyudales,pypalm]' replicas=2 +overrides.pypalm.model.forward_model.boundary_condition=inflow_outflow
```

Each resolves the run dir first from the same overrides
(`--cfg job --resolve -p paths.results_dir`), runs from the repo root, stops on
the first failing stage (`set -euo pipefail`) and prints `Done: <run dir>`. Run
them inside the dev environment (`pixi shell -e dev`). The SLURM job scripts
wrap them ([job_scripts.md](job_scripts.md)).

### 2.5 Other

- `scripts/tools/` — geometry CLIs: `prepare_case_stl.py`,
  `preprocess_udales_geometry.py`, `benchmark_geometry.py`,
  `download_urbantales_geometries.py`, `rasters_to_stl.py`; and
  `benchmark_dft_step.py`, which times DFT training steps on a fixed batch;
  `release_to_main.sh`, which merges `dev` into `main` (README, Development).
- `scripts/setup_dev_env.sh` — behind `pixi run setup-dev`.
- `scripts/start_mcp` — MCP server launcher; the server runs `run_forward.py`
  on `configs/forward.yaml` (see [mcp.md](mcp.md)).
- `scripts/register_claude.sh` — behind `pixi run -e mcp register-claude`:
  registers `start_mcp` with Claude Code after asking.
- `job_scripts/` — SLURM wrappers around the workflows and surrogate scripts
  for Snellius and DelftBlue (see [job_scripts.md](job_scripts.md)).

### Not ported from the archived setup

The ground-truth utilities (`adjust_simulations/`: trim spin-up, 32-bit
conversion, ...), the figure-creation and sweep-comparison scripts
(`figure_creation/`, `figspec/`), `compare_models.py` and
`preview_config.py` are in `archive/scripts/` only. A spin-up can be skipped
at load time with `assimilation.truth_start_time` instead of trimming.
