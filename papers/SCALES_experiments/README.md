# SCALES paper experiments

Code for the autoencoder, spin-up generator and time-stepper rollout results
of the SCALES paper
(`manuscripts/SCALES-Surrogate-for-City-scale-Atmospheric-Large-Eddy-Simulations`).

Every script runs from the repository root and reads
`papers/SCALES_experiments/configs/scales.yaml` (Hydra; override any key on the
command line). Computing and plotting are separate: a `compute_*` script runs
the models on the test split and writes small NetCDF/JSON files under
`results/`, and `plot_*` / `tables_*` scripts read only those files and write
PDFs and `.tex` tables into the manuscript. Figures can therefore be restyled
without a GPU.

```bash
# 1. Compute (GPU, cuda env). Every script is resumable and takes the GPU
#    lock `.temp/scales_campaign/gpu.lock` itself where it needs the GPU.
pixi run -e cuda python papers/SCALES_experiments/compute_ae.py            # autoencoder accuracy
pixi run -e cuda python papers/SCALES_experiments/compute_ae_fields.py     # reconstruction maps
pixi run -e cuda python papers/SCALES_experiments/compute_ae_ablation.py   # modes, baselines, cost, latent
pixi run -e cuda python papers/SCALES_experiments/compute_fm.py            # generator statistics
pixi run -e cuda python papers/SCALES_experiments/compute_fm_ensemble.py   # generator vs uDALES seed ensemble
pixi run -e cuda python papers/SCALES_experiments/compute_rollout.py       # rollouts, both setups
pixi run -e cuda python papers/SCALES_experiments/compute_rollout_extra.py # long rollouts, cost, ablations
JAX_PLATFORMS=cpu pixi run -e cuda python papers/SCALES_experiments/compute_vis3d.py  # 3D fields (after compute_rollout)
# 2. Plot (CPU, dev env): figures and tables from results/, in this order
#    (plot_fm.py and plot_ae.py read files written by the scripts before them).
for s in ae_fields ae_ablation ae fm_ensemble fm rollout rollout_extra; do
    pixi run -e dev python papers/SCALES_experiments/plot_$s.py
done
#    3D figures: pyrender + EGL venv, not pixi (see "3D figures" below)
/export/scratch1/ntm/tools/vis3d-venv/bin/python papers/SCALES_experiments/plot_vis3d.py
# 3. Tests (synthetic data, no GPU or weights)
pixi run -e dev python -m pytest papers/SCALES_experiments/tests
# 4. Build the paper
make -C manuscripts/SCALES-Surrogate-for-City-scale-Atmospheric-Large-Eddy-Simulations
```

The sections below give the stages, options and outputs of each script. Bulky
intermediate files (full rollouts, cached draws) go to the scratch folder set
in each config block; `results/` holds only the reduced files the plots read.

`results/` is not committed; rerun the compute scripts to regenerate it.

## Reduced (ICML) manuscript: how to regenerate every figure and table

The 8-page ICML version of the paper is
`manuscripts/scales_copy_reduced` locally and branch `icml-paper-experiments`
of the manuscript repository
(`manuscripts/SCALES-Surrogate-for-City-scale-Atmospheric-Large-Eddy-Simulations`,
its `FIGURES.md` points here). All its result figures and tables come from the
scripts in this folder; the TikZ architecture/training figures and the
hand-written tables (data, model sizes, training settings) live in the
manuscript only.

### Environment

Run everything from the repository root through pixi (README, Development):
the `dev` env for the plot and table scripts (CPU), the `cuda` env for the
`compute_*` scripts that run models. `--as-is` skips the lockfile sync.

```bash
pixi run -e dev --as-is python papers/SCALES_experiments/<script>.py [hydra overrides]
# e.g. only two figures, Hydra output dir out of the repo root:
pixi run -e dev --as-is python papers/SCALES_experiments/plot_stepper_fields.py \
    '+fields.only=[main_instant,main_mean]' hydra.run.dir=.temp/scales_hydra
```

Every Hydra script reads `configs/scales.yaml`; any key is overridden on the
command line (`key=value`, new keys `+key=value`), and `--help` prints the
composed config without running. The `make_*_table_scales_copy.py` scripts
use argparse (`--compact`, `--out`), `make_rollout_tables_scales_copy.py`
takes an optional positional `starts`, and `compute_rollout_aligned.py`
takes `<setup> [workers]`. `plot_stepper_3d.py` and `plot_vis3d.py` render
with pyrender and run in their own venv (`requirements-vis3d*.txt`, see
"3D figures" below; `plot_stepper_3d.py` forces Mesa's CPU rasteriser, its
docstring has the full command).

### Data and caches

- `configs/scales.yaml`: `results_dir` (`papers/SCALES_experiments/results`,
  the reduced NetCDF/JSON files every plot reads, ~19 GB, not in git);
  `bulk_dir` / `cache_dir` per block (full rollouts, cached generator draws,
  AE ablation states; set to `/export/scratch2/ntm/scales_campaign/...` on
  the group workstation: machine-specific, change them on another machine);
  `data_dir` per setup (`training_data/pyudales_realistic`,
  `training_data/pyudales_barcelona_finetune_test`,
  `training_data/pyudales_paris*`).
- The rollout figures read caches in `{results_dir}/rollout_figs/`
  (`fields_*.nc`, `stats_parts/`, `long_reductions/`, `starts_*.nc`,
  `render3d/`, `paris/`). The raw UrbanTALES and Barcelona full-length
  rollouts are no longer local (they are on Snellius under
  `/projects/prjs2304/squamish/`; `HANDOVER_snellius.md` describes the
  Snellius campaign and its folders), so those panels are drawn from the
  caches: do not pass `force` for them. Paris rollouts are local in
  `rollout_extra.bulk_dir` (`/export/scratch2/ntm/scales_campaign/step-analysis/paris*`).
- The AE table also reads `results_local_blend/` and `results_local12/`
  (`compute_ae.py` with another `results_dir`, local only).

### Pipeline order

1. Compute (GPU, `cuda` env; see the sections below): `compute_ae.py`,
   `compute_ae_fields.py`, `compute_ae_ablation.py`, `compute_fm.py`,
   `compute_fm_ensemble.py`, `compute_fm_lsd.py`, `compute_rollout.py`
   (then `compute_rollout_aligned.py <setup>`), `compute_rollout_extra.py`,
   `compute_paris_table.py`, `compute_paris_stats.py`, `compute_paris_long.py`,
   `compute_vis3d.py`.
2. Full-paper figures and tables (they write into
   `manuscripts/scales_copy/`, hard-coded): `plot_geometries.py`,
   `plot_ae_appendix.py`, `plot_fm_pdfs.py`, `plot_fm_examples.py`,
   `plot_fm_spectra.py`, `plot_stepper_fields.py`, `plot_stepper_metrics.py`,
   `plot_stepper_stats.py`, `plot_stepper_starts.py`, `plot_stepper_3d.py`,
   `make_ae_table_scales_copy.py`, `make_fm_table_scales_copy.py`,
   `make_rollout_tables_scales_copy.py` (and `... starts`). These also fill
   the `rollout_figs/` caches that step 3 reads.
3. Reduced-paper-only items (they write into `manuscripts/scales_copy_reduced/`):
   `plot_reduced_curves.py`, `plot_reduced_fields.py`,
   `make_ae_table_scales_copy.py --compact`, `make_fm_table_scales_copy.py --compact`.
4. Copy the step-2 outputs the reduced paper uses (identical files):

   ```bash
   cd manuscripts && for f in $(cd scales_copy_reduced && ls figures/results/*.pdf \
       figures/results/stepper/*.pdf tables/*.tex); do
     [ -f scales_copy/$f ] && command cp -f scales_copy/$f scales_copy_reduced/$f; done
   ```

   To write straight into another manuscript checkout, change the module
   constant (`FIGURES`, `FIG_DIR`, `FIGURE` or `OUT`) at the top of the
   script; `plot_ae_appendix.py` takes `figures_dir=... tables_dir=...` and
   the compact tables `--out PATH`.

### Figure and table map

Numbers and labels from `scales_copy_reduced/build/main.aux` (61 figures,
17 tables). Commands are `pixi run -e dev --as-is python
papers/SCALES_experiments/<script>` unless marked; "fig dir" is
`figures/results/` and "stepper/" is `figures/results/stepper/` of the
manuscript; (full) = written to `manuscripts/scales_copy/`, (red.) = written
to `manuscripts/scales_copy_reduced/`.

| # | Label | File | Script and options | Writes |
|---|---|---|---|---|
| Fig. 1 | `fig:overview` | `figures/overview.tex` + `figures/tikz/thumbs/ov_*.png` | TikZ, hand-made (thumbnails not produced here) | - |
| Tab. 1 | `tab:data-compact` | inline in `sections/data.tex` | hand-written | - |
| Tab. 2 | `tab:rollout` | `tables/rollout.tex` | `make_rollout_tables_scales_copy.py` | (full) tables/ |
| Fig. 2 | `fig:spectra-compact` | stepper/`stepper_spectra_compact.pdf` | `plot_reduced_curves.py '+reduced_curves.only=[spectra]'` | (red.) |
| Fig. 3 | `fig:skill-compact` | stepper/`stepper_skill_compact.pdf` | `plot_reduced_curves.py '+reduced_curves.only=[skill]'` | (red.) |
| Fig. 4 | `fig:fields-compact` | stepper/`stepper_fields_compact.pdf` | `plot_reduced_fields.py` | (red.) |
| Tab. 3 | `tab:ae-compact` | `tables/ae_compact.tex` | `make_ae_table_scales_copy.py --compact [--out PATH]` | (red.) |
| Fig. 5 | `fig:starts-compact` | stepper/`stepper_starts_wide.pdf` | `plot_reduced_curves.py '+reduced_curves.only=[wide]'` | (red.) |
| Tab. 4 | `tab:fm-compact` | `tables/fm_compact.tex` | `make_fm_table_scales_copy.py --compact [--out PATH]` | (red.) |
| Tab. 5 | `tab:training-data` | inline (appendix A) | hand-written | - |
| Fig. 6 | `fig:geometries` | fig dir `geometries.pdf` | `plot_geometries.py` | (full) |
| Tab. 6-12 | `tab:models`, `tab:ae-sizes`, `tab:train-settings`, `tab:arch-fm`, `tab:arch-dft`, `tab:train-dft`, `tab:train-baselines` | inline (appendices B-F) | hand-written | - |
| Fig. 7-13 | `fig:ae-architecture`, `fig:spatial-modes`, `fig:ae-training`, `fig:fm-architecture`, `fig:fm-training`, `fig:dft-architecture`, `fig:dft-training` | `figures/{ae,fm,dft}/*.tex`, `figures/spatial_modes.tex` + `figures/tikz/thumbs/` | TikZ, hand-made (synthetic thumbnails) | - |
| Fig. 14 | `fig:ae-fields` | fig dir `ae_fields_main.pdf` | **not traced**: no current script writes this name (closest: `plot_ae_fields.plot_main` on `results/ae_fields/main_cases.nc`, not called by `run`) | - |
| Fig. 15 | `fig:ae-error-height` | fig dir `ae_error_height.pdf` | `plot_ae_appendix.py figures_dir=manuscripts/scales_copy/figures/results tables_dir=manuscripts/scales_copy/tables` | `figures_dir` |
| Fig. 16 | `fig:ae-error-wall` | fig dir `ae_error_wall.pdf` | `plot_ae_appendix.py` (as Fig. 15) | `figures_dir` |
| Fig. 17 | `fig:ae-spectra` | fig dir `ae_spectra.pdf` | `plot_ae_appendix.py` (as Fig. 15) | `figures_dir` |
| Tab. 13 | `tab:ae-seen-unseen` | `tables/ae_seen_unseen.tex` | `make_ae_table_scales_copy.py` | (full) tables/ |
| Tab. 14 | `tab:ae-modes` | `tables/ae_modes_accuracy.tex` | `make_ae_table_scales_copy.py` (this version; `plot_ae_appendix.py` writes an older one of the same name) | (full) tables/ |
| Fig. 18 | `fig:ae-fields-components` | fig dir `ae_fields_components.pdf` | `plot_ae_appendix.py` (as Fig. 15) | `figures_dir` |
| Tab. 15 | `tab:fm-ensemble` | `tables/fm_seed_ensemble.tex` | `make_fm_table_scales_copy.py` | (full) tables/ |
| Tab. 16 | `tab:rollout-full` | `tables/rollout_full.tex` | `make_rollout_tables_scales_copy.py` | (full) tables/ |
| Fig. 19 | `fig:fm-pdf-speed` | fig dir `fm_pdf_speed.pdf` | `OMP_NUM_THREADS=4 ... plot_fm_pdfs.py` | (full) |
| Fig. 20 | `fig:fm-examples` | fig dir `fm_examples.pdf` | `plot_fm_examples.py` | (full) |
| Fig. 21 | `fig:fm-pdf-heights` | fig dir `fm_pdf_heights.pdf` | `plot_fm_pdfs.py` | (full) |
| Fig. 22 | `fig:fm-pdf-vorticity` | fig dir `fm_pdf_vorticity.pdf` | `plot_fm_pdfs.py` | (full) |
| Fig. 23 | `fig:fm-spectra` | fig dir `fm_spectra.pdf` | `OMP_NUM_THREADS=4 ... plot_fm_spectra.py` | (full) |
| Fig. 24 | `fig:rollout-fields` | stepper/`stepper_fields_main_instant.pdf` | `plot_stepper_fields.py '+fields.only=[main_instant]'` | (full) |
| Fig. 25 | `fig:rollout-mean` | stepper/`stepper_fields_main_mean.pdf` | `plot_stepper_fields.py '+fields.only=[main_mean]'` | (full) |
| Fig. 26 | `fig:rollout-skill` | stepper/`stepper_metrics_skill.pdf` | `plot_stepper_metrics.py '+stepper_metrics.only=[skill]'` | (full) |
| Fig. 27 | `fig:rollout-spectra` | stepper/`stepper_stats_spectra.pdf` | `plot_stepper_stats.py '+stepper_stats.only=[spectra]'` | (full) |
| Fig. 28 | `fig:rollout-q` | stepper/`stepper_3d_q_main.pdf` | vis3d venv: `plot_stepper_3d.py '+stepper_3d.figures=[q_main]'` (env vars in its docstring) | (full) |
| Fig. 29 | `fig:rollout-starts` | stepper/`stepper_starts_skill.pdf` | `plot_stepper_starts.py '+stepper_starts.only=[skill]'` | (full) |
| Fig. 30-33 | `fig:cand-metrics-{energy,height,wall,barcelona-regimes}` | stepper/`stepper_metrics_<name>.pdf` | `plot_stepper_metrics.py '+stepper_metrics.only=[energy,height,wall,barcelona_regimes]'` | (full) |
| Fig. 34-45 | `fig:cand-fields-{evolution-ped,evolution-canopy,tke}[-barcelona,-paris]`, `-small-scales[-paris]`, `-xz-components` | stepper/`stepper_fields_<name>.pdf` | `plot_stepper_fields.py '+fields.only=[<name>,...]'` (names: `evolution_ped`, `evolution_canopy`, `tke` with suffix `''`/`_barcelona`/`_paris`, `small_scales`, `small_scales_paris`, `xz_components`) | (full) |
| Fig. 46-50 | `fig:cand-stats-{spectra-components,profiles,pdf-speed,pdf-fluctuations,pdf-vorticity}` | stepper/`stepper_stats_<name>.pdf` | `plot_stepper_stats.py '+stepper_stats.only=[spectra_components,profiles,pdf_speed,pdf_fluctuations,pdf_vorticity]'` | (full) |
| Fig. 51-54 | `fig:cand-3d-q-evolution[-barcelona,-paris]`, `fig:cand-3d-tke` | stepper/`stepper_3d_q_evolution[_barcelona,_paris].pdf`, `stepper_3d_tke.pdf` | vis3d venv: `plot_stepper_3d.py '+stepper_3d.figures=[q_evolution,tke]'` | (full) |
| Tab. 17 | `tab:cand-starts` | `tables/rollout_starts.tex` | `make_rollout_tables_scales_copy.py starts` | (full) tables/ |
| Fig. 55-58 | `fig:cand-starts-maps-{ped,canopy}-{barcelona,paris}` | stepper/`stepper_starts_maps_<name>.pdf` | `plot_stepper_starts.py '+stepper_starts.only=[maps_ped_barcelona,maps_canopy_barcelona,maps_ped_paris,maps_canopy_paris]'` | (full) |
| Fig. 59-61 | `fig:cand-starts-{energy,spectra,late-stats}` | stepper/`stepper_starts_<name>.pdf` | `plot_stepper_starts.py '+stepper_starts.only=[energy,spectra,late_stats]'` | (full) |

`plot_ae_appendix.py`'s default `figures_dir` / `tables_dir` is the
manuscript repository, so the overrides above are needed only to write into
`scales_copy`. Each script prints the numbers quoted in the captions and text.

## Data and models

- Test data: `training_data/pyudales_realistic`, split `test` (10 held-out
  UrbanTALES geometries, 120 snapshots each at 5 s, grids 32 x (128-256) x
  (128-240) cells at 4 m).
- Autoencoder: `model_weights/tadpole_ae_b_realistic` (Tadpole size B, local
  mode, 16x32x32 tiles; the SCALES AE) and `model_weights/tadpole_ae_s_realistic`
  (size S, same tiles, half the latent channels).
- Generator: `model_weights/lg_b_realistic` (latent flow matching, 6-block
  adaLN transformer of width 512 with the Gaussian skip; contains a copy of
  the size-B autoencoder, matching fingerprint).
- Rollouts (`rollout.setups`): the pre-trained UrbanTALES steppers
  (SCALES `dft_b_realistic`, its size variant `dft_s_realistic`,
  `local_fno_realistic`, `ssrolling_realistic`) on the 10 `pyudales_realistic`
  test trajectories; on the 5 test trajectories of
  `training_data/pyudales_barcelona_finetune_test` (fixed geometry, 224 x 224 x
  32 cells at 4 m, 720 snapshots at 5 s) the same models zero-shot plus the
  fine-tuned baselines `local_fno_barcelona`, `ssrolling_barcelona` (trained on
  `pyudales_barcelona_finetune`). There is no fine-tuned SCALES stepper: SCALES
  is zero-shot on Barcelona, and every table and figure says so.

## Figures and tables of the full manuscript (`figures_dir`)

Main text (8-page limit, so few items):

| Item | Content | Script | Output |
|---|---|---|---|
| Fig. (`figure*`) | the AE reconstruction panels of `results/ae_fields/main_slots_cases.nc` with two generator draws per case (Barcelona zero-shot) | `plot_fm.py` | `figures/results/ae_fm_fields_main.pdf` |
| Tab. `tab:ae-accuracy` | AE B and the best equal-compression (8x) baseline on UrbanTALES test (POD) and Barcelona (zero-shot; DCT, POD excluded): nRMSE, L2rel(w), sub-32 m spectral energy ratio | `plot_ae.py` | `tables/ae_accuracy.tex` |
| Tab. `tab:fm-accuracy` (column) | Generator vs the uDALES floor (metrics as rows), plus the seed-ensemble block from `results/fm_ensemble/summary.json` | `plot_fm.py` | `tables/fm_accuracy.tex` |
| Tab. rollout main | UrbanTALES (pre-trained) and Barcelona (zero-shot / fine-tuned) row blocks: SCALES, Local-FNO, SSRolling, persistence, time mean; parameters, nRMSE (% of U_in) at 25 s and 50 s, t_ACC, time-mean pedestrian speed error with its uDALES floor | `plot_rollout.py` | `tables/rollout_main.tex` |
| Fig. rollout (`figure*`) | \|u\| at 2 m at 50 s for an unseen layout (uDALES, SCALES, SSRolling, Local-FNO) and nRMSE vs lead time on both datasets | `plot_rollout.py` | `figures/results/rollout_main.pdf` |

Appendix: AE accuracy (see "Autoencoder accuracy" below: per-variable table,
retained spectral energy and error vs wall distance), spatial modes and
baselines (`plot_ae_ablation.py`); generator results (see "Spin-up generator" below);
rollouts (`appendices/stepper_results.tex`; see "Time-stepper rollouts" below).

### Autoencoder accuracy (`compute_ae.py`, `plot_ae.py`)

```bash
# GPU + CPU, ~1 h per model (the two can run side by side; the GPU part takes
# the campaign's GPU flock itself, per trajectory, so do not wrap it in flock)
pixi run -e cuda python papers/SCALES_experiments/compute_ae.py 'autoencoder.models=[model_weights/tadpole_ae_b_realistic]'
pixi run -e cuda python papers/SCALES_experiments/compute_ae.py 'autoencoder.models=[model_weights/tadpole_ae_s_realistic]'
# CPU: figures and tables
pixi run -e dev python papers/SCALES_experiments/plot_ae.py
```

Settings: `autoencoder` in `configs/scales.yaml`. Both autoencoders (local
mode, posterior-mean latent) reconstruct whole snapshots: all 120 of each of
the 10 UrbanTALES test trajectories, and 120 of the 720 of each of the 5
Barcelona test trajectories (every 6th, 30 s apart; zero-shot: the AE never
saw Barcelona). Per (model, dataset, trajectory) one `results/ae/<model>/
<dataset>/traj_XX.nc` holds reduced statistics only (sums per snapshot, per
level and per (level, wall-distance bin), |error| histogram, x/y line spectra
per band, interior-cell divergence/vorticity, time-mean/TKE sums, 2000 sampled
cells per snapshot); existing files are skipped, so a crash resumes. Each
(model, dataset) then gets `summary.json` (per-trajectory scalars, mean / std
/ min / max across trajectories, seen / unseen groups, pooled values,
definitions) and `pooled.nc` (curves for the figures). Metric definitions:
module docstring of `compute_ae.py` and `summary.json` `definitions`.
Figure `ae_main.pdf` (appendix, column); tables `ae_accuracy.tex` (main: the
equal-compression baseline row from `results/ae_ablation/main_baseline.json`
and the autoencoder with the same compression ratio, B) and
`ae_accuracy_full` (appendix). The script also prints the nRMSE on the seen
and unseen UrbanTALES layouts quoted in the appendix text. Compression is per velocity
component (8 for B, 16 for S).
Trajectory display names: `plot_ae.trajectory_labels`. Colours: B (the SCALES AE) teal solid, S purple dashed
(`style.AE_MODEL_LINES`).

### Autoencoder reconstruction maps (`compute_ae_fields.py`, `plot_ae_fields.py`)

```bash
# GPU, ~3 min: one whole snapshot per trajectory through size B (all 10
# UrbanTALES test + 5 Barcelona trajectories) and size S (compare cases)
flock .temp/scales_campaign/gpu.lock pixi run -e cuda python papers/SCALES_experiments/compute_ae_fields.py
# CPU: the main figure's panels (plot_fm.py draws the figure)
pixi run -e dev python papers/SCALES_experiments/plot_ae_fields.py
```

Settings: `autoencoder_fields` in `configs/scales.yaml` (snapshot
`time_index` per setup: 60 = 300 s for UrbanTALES, 360 = 1805 s for
Barcelona; heights; the main-figure cases). Local mode, posterior-mean
latent. The compute script stores only planes (`results/ae_fields/<setup>/
traj_XX_<model>.nc`: horizontal levels, x-z planes through the tallest
building and the densest row, y-z plane through the tallest building, with
the inflow speed/angle of that snapshot) and skips files that exist, so it
resumes. Barcelona is never seen by the autoencoder (zero-shot); the
UrbanTALES seen/unseen marker is the STL-hash check (`seen_in_training`).
Outputs: `results/ae_fields/main_slots_cases.nc` (the panels of the main
field figure, AU-Bri-V1 and Barcelona 1, with two empty columns that
`plot_fm.py` fills with generator draws for `ae_fm_fields_main.pdf`); the
script also holds the field-plotting helpers of the other plot scripts.
Error maps are recon - uDALES, signed, red-blue, at `plot.error_m_s`; buildings are grey with a dark outline (`style.BUILDING_EDGE_*`).
Trajectory names follow `trajectory_name` (layout; a repeated layout gets its
trajectory-mean inflow angle from `results/ae`; Barcelona 1-5). Captions' numbers (snapshot, crop / zoom windows, crop RMSE, rms values) are in
`results/ae_fields/plot_info.json`.

### Autoencoder ablations (`compute_ae_ablation.py`, `plot_ae_ablation.py`)

Spatial modes, the autoencoder as the time-stepper deploys it, cost,
equal-compression baselines, latent statistics and training curves of the S
and B autoencoders, on the same evenly spaced snapshots
(`autoencoder_ablation.snapshots_per_trajectory`, 12 per trajectory) of the
UrbanTALES and Barcelona test splits. Settings: `autoencoder_ablation` in
`configs/scales.yaml`. Each stage caches one file per variant and trajectory
(`results/ae_ablation/cache/`; evaluated states and POD Gram matrices in
`baselines.pod.bulk_dir` on scratch2), so reruns resume. The GPU stages take
the campaign's GPU flock per trajectory themselves (do not wrap them in
flock), except `timing`, which needs the GPU alone.

```bash
# GPU: frozen weights in local / local_blend (blended) / global mode; the stepper-adapted
# autoencoder (dft_{s,b}_realistic, global); latent statistics; POD
pixi run -e cuda python papers/SCALES_experiments/compute_ae_ablation.py 'autoencoder_ablation.stages=[modes,deployed,latent,pod]'
flock .temp/scales_campaign/gpu.lock pixi run -e cuda python papers/SCALES_experiments/compute_ae_ablation.py 'autoencoder_ablation.stages=[timing]'
# CPU: pooling / DCT baselines, then combine the caches, figures and tables
pixi run -e dev python papers/SCALES_experiments/compute_ae_ablation.py 'autoencoder_ablation.stages=[baselines,summarize]' device=cpu
pixi run -e dev python papers/SCALES_experiments/plot_ae_ablation.py
```

Outputs: `results/ae_ablation/{summary.json, main_baseline.json,
tile_position.nc, latent.nc, seam_slices.nc, timing.json, training.json}`;
tables `ae_modes.tex` (size B, single column) and `ae_baselines.tex` (size B
vs the 8x baselines; marks the main table's baseline row) (appendix).
`plot_ae_ablation.py` prints the padded-tile penalty quoted in the appendix
text. The latent, timing and tile-position outputs are no longer plotted.
Per-trajectory metrics use `compute_ae.py`'s definitions and functions
(nRMSE, rel. L2, R², rho_E and
LSD_y on spanwise lines above the canopy), reported as mean ± population std
across trajectories; the jump ratio and the edge-tile analysis are defined in
the module docstring. The POD baseline is fitted leave-one-trajectory-out on
test snapshots outside the evaluated subset (the UrbanTALES training split is
not on this machine; on Barcelona that is the same geometry).

### Spin-up generator (`compute_fm.py`, `plot_fm.py`)

```bash
# GPU + CPU, ~1.5 h: per trajectory the GPU part takes the campaign's GPU
# flock itself (per source), so do not wrap it in flock
OMP_NUM_THREADS=8 pixi run -e cuda python papers/SCALES_experiments/compute_fm.py
# CPU: figures and tables (also needs results/ae_fields for ae_fm_fields_main)
pixi run -e dev python papers/SCALES_experiments/plot_fm.py
```

Settings: `generator` and `figures` in `configs/scales.yaml`. On each of the
10 UrbanTALES test trajectories, 12 snapshots evenly spread in time; per
snapshot 4 generator draws (Euler, 50 steps, the paper's sampler) with its
inflow history, the same noise with three conditioning ablations (constant
history, shuffled history, mean inflow), the autoencoder reconstruction, the
uDALES snapshots 5, 30 and 60 s later (30 s: the sampling floor of the tables)
and a seed-0 sampler sweep (Euler 1-100 steps, Heun 1-50 steps). Generated
sources are scored per seed (12 samples, like uDALES) and averaged over the
seeds; tables give mean ± std across trajectories. Each trajectory writes
`results/fm/traj/traj_XX.nc` (reduced statistics: level sums, values at fixed
cells, line spectra, divergence/vorticity mean squares, Reynolds stresses,
temporal sums, draw distances) and `results/fm/slices/realistic_traj_XX.nc`
(planes of snapshot `figures.time_index` with 8 draws); existing files are
skipped, so a crash resumes. Stage `barcelona` draws the Barcelona snapshot of
the combined field figure zero-shot, `timing` measures seconds and GPU memory
per sample (batch 1), `summarize` writes `summary.json`, `pooled.nc` and
`training.json`. The full latent token moments go to `generator.bulk_dir`
(scratch2). Metric definitions: module docstring of `compute_fm.py`; the
physics metrics are `compute_ae`'s (`physics_sums`, `temporal_sums`) and the
spectra `compute_ae.line_spectra`, so the numbers compare with the
autoencoder tables. Figures: `ae_fm_fields_main` (main text), appendix
`fm_step_sweep` (column: W1, LSD, seconds per sample), `fm_profiles`
(per-trajectory <u>, u/v/w_rms, <u'u'>, <u'w'> normalised by the inflow
speed), `fm_spectra` (along y), `fm_samples` (`figures.sample_trajectories`
at `figures.heights_m`, with x-z planes); tables `fm_accuracy` (main; its
seed-ensemble block is read from `results/fm_ensemble/summary.json`) and
`fm_statistics` (all sources incl. the conditioning ablations). The
generator timing and the uDALES spin-up time are in `summary.json`
(`timing`, `spinup_time_s`). The per-trajectory scalars are in `summary.json`
(`trajectories[i].scalars.<source>.<key>`, e.g. `generated.w1`, `.lsd`,
`.div_ratio`).

### Generator vs the uDALES seed ensemble (`compute_fm_ensemble.py`, `plot_fm_ensemble.py`)

```bash
# GPU (takes the campaign's GPU flock itself, per geometry) + CPU metrics
OMP_NUM_THREADS=8 pixi run -e cuda python papers/SCALES_experiments/compute_fm_ensemble.py
# CPU: figures and tables
pixi run -e dev python papers/SCALES_experiments/plot_fm_ensemble.py
```

Settings: `generator_ensemble` in `configs/scales.yaml`. Data:
`training_data/pyudales_realistic_seed_ensemble`, per test geometry 63-64
uDALES runs of the test trajectory's geometry and inflow that differ only in
their seeds (initial-condition noise and synthetic inlet turbulence), each at
the reference's first frame after its 300-1500 s spin-up (sample 4 lacks
member 59, sample 6 member 40). Per geometry the generator draws 64 samples
(50 Euler steps, draw k's noise fixed by (seed, sample, k)) conditioned on the
geometry and the members' inflow, `params_hist_for(traj, 0)` (the first inflow
row repeated over the 12-step history, i.e. constant inflow as in the uDALES
spin-up); every member also goes through the autoencoder (the ceiling).
Metrics (definitions in the module docstring): RMSE of the ensemble mean,
std ratio and std-map correlation, spread-skill ratio, fair CRPS and rank
histograms (overall, per height band and wall-distance bin), whole-field
energy distance, ensemble TKE, Reynolds stresses, two-point correlations and
integral lengths; split-half floors (uDALES half vs half, generator half vs
the same uDALES half) and the same metrics vs ensemble size; constant-history
sweeps of inflow speed and angle on `conditioning.samples`. Draws and
reconstructions are cached in `cache_dir` (scratch2), results
(`results/fm_ensemble/sample_XXXX.{json,nc}`, `cond_XXXX.nc`) are skipped when
present, so the run resumes per geometry. The `summarize` stage (CPU) writes
`results/fm_ensemble/summary.json` (mean and population std across all /
unseen / seen geometries of RMSE_mu, floor-corrected bias, rho_TKE, r_sigma,
SSR, RI, CRPS ratio, ED, rho_ell; read by the main generator table). Figures
`fm_ens_maps` (2 m and x-z plane), `fm_ens_turbulence` (RMSE of the ensemble
mean vs ensemble size, rho_TKE(z), rank histogram of |u|, integral lengths),
`fm_ens_conditioning`; tables `fm_ensemble.tex` and `fm_per_geometry.tex`
(single-sample + ensemble metrics per geometry; also reads
`results/fm/summary.json`), all appendix. The RI of |u| per height band and
wall-distance bin (caption of `fm_ens_turbulence`) goes to
`results/fm_ensemble/plot_info.json` (`ri_speed_bands`).

### Time-stepper rollouts (`compute_rollout.py`, `plot_rollout.py`)

```bash
export PIXI_CACHE_DIR=/export/scratch1/ntm/.cache/pixi; P=/export/scratch1/ntm/tools/pixi-0.80/pixi
# GPU, ~1 h: every model on every test trajectory of both setups; the script
# takes the campaign's GPU flock itself (per trajectory and model group), so do
# not wrap it in flock; resumable (a trajectory whose rollouts exist is skipped)
$P run -e cuda --as-is python papers/SCALES_experiments/compute_rollout.py 'rollout.stages=[rollouts]'
# CPU, ~10 min per setup (4 processes, ~8 GB RAM each): scoring
$P run -e dev --as-is python papers/SCALES_experiments/compute_rollout.py 'rollout.stages=[score]'
# CPU, ~30 min: nRMSE in % of U_in, ACC about the full-trajectory mean, the
# time-mean reference, floors, training facts
$P run -e dev --as-is python papers/SCALES_experiments/compute_rollout.py 'rollout.stages=[skill]'
# CPU: figures and tables
$P run -e dev --as-is python papers/SCALES_experiments/plot_rollout.py
```

The manuscript tables use one definition per metric (manuscript appendix
"Evaluation metrics"), the autoencoder's: nRMSE per state in units of that
state's inflow speed (RMS over the states), mean-velocity and TKE error as
relative L2 errors of the time-mean and TKE fields (u, v, w), divergence ratio
from the RMS pooled over the states, and LSD / small-eddy energy (16-32 m) from
the spanwise single-state spectra of u + v + w on the levels above the
buildings. For the rollouts, `compute_rollout_aligned.py <setup> [workers]`
(CPU, reads the full rollouts, ~1 h for both setups) writes
`results/rollout/<setup>/aligned.nc`, and `make_rollout_tables_scales_copy.py`
applies these definitions (the older `spectra_db_u_mid`, `mean_u_rmse`,
`tke_rmse` and the nRMSE in units of the trajectory-mean inflow speed stay in
`per_sample/` and `skill/`). For the seed ensemble, `compute_fm_lsd.py` (CPU)
writes `results/fm_ensemble/lsd_single.json`, which
`make_fm_table_scales_copy.py` uses for the spectral LSD (the older `spec_lsd`
of the fluctuation spectra at 2 m and k_c stays in `summary.json`).
`make_ae_table_scales_copy.py` computes the small-eddy energy from the
`ae_ablation` caches.

Every model starts from the same true frame (frame 1; Local-FNO and SSRolling
take frames 0 and 1) of every test trajectory (10 UrbanTALES, 5 Barcelona; one
start frame each) and runs `rollout.max_steps` = 50 steps of 5 s. Every model
gets the truth run's own uDALES inlet turbulence in the same mode, `replace`
(in place of the model's own fluctuations about its y-mean where the frame's
new inflow reached, ramp of 4 columns; `rollout.inlet_turbulence`), and is
y-periodic. The earlier add-mode baseline rollouts are kept in
`/export/scratch2/ntm/scales_campaign/step-rollout/<setup>/rollouts_add_mode_baselines/`
(their scores in `old_add_mode_results/`). The
rollouts record this in their attrs (`inlet_turbulence_mode`, `periodic_y`).
`run_models.py` refuses models trained on different data, so on Barcelona the
zero-shot UrbanTALES models and the fine-tuned baselines run as two groups
(same start frame) into one run dir.

**For colleagues (step-analysis):** the run dirs are
`results/rollout/{realistic,barcelona}/` (`config.yaml`, `models.yaml`,
`metrics.{yaml,nc}`, `per_sample/`, `slices/`), and the full rollout fields
are in `results/rollout/<setup>/rollouts/<label>/sample_<NNNN>.nc`, a symlink
to `/export/scratch2/ntm/scales_campaign/step-rollout/<setup>/rollouts/`
(labels = model folder names: `dft_b_realistic`, `dft_s_realistic`,
`local_fno_realistic`, `ssrolling_realistic`, and on Barcelona also
`local_fno_barcelona`, `ssrolling_barcelona`; leads 1..50 from frame 1).
`compute_rollout.comparison_config(cfg, setup, group=None)` returns the
resolved `configs/comparison.yaml` of a setup (pass `group`, a training-data
folder name such as `pyudales_barcelona_finetune`, to get one
`run_models.py`-compatible group; `model_entries(cfg, setup)` lists them).
compute_metrics.py's raw per-trajectory scores are cached in
`/export/scratch2/ntm/scales_campaign/step-rollout/<setup>/scores/`.

Outputs (main text): `tables/rollout_main.tex` and `figures/results/rollout_main.pdf`
(`figure*`). Appendix: `rollout_full_<setup>.tex` (`<setup>` = `realistic`,
`barcelona`), `rollout_per_trajectory.tex` (both setups), `rollout_training.tex`;
figures `rollout_curves` (volume ACC, TKE ratio, canopy-top spectrum and density
of u'), `rollout_profiles` (column), `rollout_mean_speed`, `rollout_wall_height`,
`rollout_slices_barcelona` (last of `slice_leads` only). The main
velocity scale is the trajectory-mean inflow speed U_in (nRMSE in %); ACC is
about the full-trajectory uDALES mean; "Time mean" is that mean as a constant
prediction; the floor compares the first and second half of the uDALES window.
Definitions: the module docstrings and
`scripts/surrogate_comparison/metrics_reference.pdf`.

### Time-stepper analysis (`compute_rollout_extra.py`, `plot_rollout_extra.py`)

```bash
# GPU + CPU: the GPU stages take the campaign's GPU flock themselves, per
# rollout (do not wrap the command in flock); resumable (finished rollouts skipped)
OMP_NUM_THREADS=8 pixi run -e cuda python papers/SCALES_experiments/compute_rollout_extra.py
# CPU: figures and tables
pixi run -e dev python papers/SCALES_experiments/plot_rollout_extra.py
```

Settings: `rollout_extra` in `configs/scales.yaml`. Independent of
`compute_rollout.py`: it rolls every model out itself (same loading and
per-architecture inference settings as `scripts/surrogate_comparison/run_models.py`,
`model_defaults` of `configs/comparison.yaml`: SCALES y-periodic with
replace-mode inlet turbulence, the baselines with it added) and reduces each
frame on the fly, so the 718-step Barcelona rollouts need no disk for full
fields. Per rollout, `bulk_dir/<setup>/<source>/traj_XX.nc` (scratch2, ~1 GB
for Barcelona) holds the per-lead curves (RMSE, pedestrian RMSE, ACC, kinetic
and fluctuation energy, max speed), per-cell time mean and covariance per lead
block, and u, v, w at 2 m and the canopy top every lead. Stages: `truth` (CPU:
uDALES' window mean, reference scales, its own reductions, persistence and
climatology), `long` (every model, whole trajectories: UrbanTALES 118 leads,
Barcelona 718 leads = 1 h; on Barcelona SCALES is zero-shot, the baselines
fine-tuned), `cost` (s/step, peak memory, Barcelona's start state tiled to
larger domains, SCALES encoder / stepper / decoder split), `inlet` (the
inlet-turbulence fairness matrix: SCALES, Local-FNO, SSRolling each with the
inlet turbulence off / added / replaced, plus a fresh realisation in each
model's default mode, 50 leads), `generated`
(SCALES from a `lg_b_realistic` sample at the start frame), `ablation`
(inlet turbulence off / added, not y-periodic), `starts` (50 leads from
frames 1, 21, 41, 61), `summarize` (CPU). Late window: last `late_blocks` of
`blocks` lead blocks; the sampling floor is uDALES over its first window
against its late window. Velocities are normalised by the trajectory-mean inflow speed U_in (nRMSE in
% of U_in); ACC and the "uDALES time mean" reference predictor use uDALES'
mean over the whole stored trajectory. Long rollouts checkpoint every 60 leads
(`*.partial.pt`), so a CUDA fault costs little: rerun the same command.
Definitions: module docstring of
`compute_rollout_extra.py`. Outputs `results/rollout_extra/` (including
`cost.json` and `start_frames.json` for the main table); figures
`rollout_long_curves` (column), `rollout_ablation` (column),
`rollout_generated_init`; tables `rollout_long`, `rollout_cost`,
`rollout_inlet` (all appendix). `starts.json` (start-frame sensitivity) is
quoted in the appendix text; the cost split of a SCALES step is in the
`rollout_cost.tex` header. With `+rollout_extra.plot_extras=true` also
`rollout_long_stats`, `rollout_long_maps_<setup>`, `rollout_starts` and the
tables `rollout_long_seen`, `rollout_speedup_column`, `rollout_ablation`,
`rollout_generated_init` (not in the paper). Tests:
`tests/test_rollout_extra.py`.

### 3D figures (`compute_vis3d.py`, `plot_vis3d.py`)

```bash
export PIXI_CACHE_DIR=/export/scratch1/ntm/.cache/pixi; P=/export/scratch1/ntm/tools/pixi-0.80/pixi
# ~2 min. Stage rollout (CPU) copies frames out of compute_rollout.py's stored
# rollouts (run that first); stage generator (GPU, takes the campaign's GPU
# flock itself: do not wrap the command in flock) draws the generator samples.
JAX_PLATFORMS=cpu $P run -e cuda --as-is python papers/SCALES_experiments/compute_vis3d.py
# ~10 s on the GPU (EGL): vis3d_hero
/export/scratch1/ntm/tools/vis3d-venv/bin/python papers/SCALES_experiments/plot_vis3d.py
```

The renders use pyrender on NVIDIA EGL (headless OpenGL), which the pixi envs
do not carry (no pyvista / VTK either), so `plot_vis3d.py` runs in its own
venv. Rebuild it with (the override lifts pyrender 0.1.45's PyOpenGL 3.1.0
pin; newer PyOpenGL breaks under EGL, numpy 2 breaks pyrender):

```bash
export UV_CACHE_DIR=/export/scratch1/ntm/.cache/uv
uv venv --python 3.11 /export/scratch1/ntm/tools/vis3d-venv
uv pip install --python /export/scratch1/ntm/tools/vis3d-venv/bin/python \
    -r papers/SCALES_experiments/requirements-vis3d.txt \
    --override papers/SCALES_experiments/requirements-vis3d-override.txt
```

Settings: `vis3d` in `configs/scales.yaml`. Cases are those of the main field
figure: the unseen UrbanTALES layout AU-Bri-V1 (realistic 3) and Barcelona 1
(barcelona 0). `results/vis3d/rollout_<setup>_traj_XX.nc` hold u, v, w of
uDALES and the stored 50-step rollouts (y-periodic, the truth run's inlet
turbulence in replace mode, ramp 4: the rollouts of the tables) at leads 5,
10, 50 (25, 50, 250 s); `generator_realistic_traj_03.nc` the uDALES snapshot
60 (300 s) and two `lg_b_realistic` draws (Euler, 50 steps; seeds 5000, 5001
= the first two draws of compute_fm.py's figure snapshot, checked against
`results/fm/slices`, attr `max_abs_diff_vs_fm_slices`). ~135 MB in all
(zlib, 1 mm/s quantisation); only the Barcelona rollout frame is plotted (the
other files are not used by the paper any more). Figure (`figures/results/`):
`vis3d_hero` (column, one uDALES Barcelona frame, Q-criterion isosurfaces
coloured by |u|; not in the paper at present). Definitions and rendering choices: module
docstring of `plot_vis3d.py`; caption numbers (thresholds in s^-2, inflow,
times, isosurface sizes) in `results/vis3d/plot_info.json`. Tests:
`tests/test_vis3d.py`.

## Conventions

- Style: `style.py` (ICML sizes, STIX/Times text at 7-8 pt, `SOURCE_COLORS`,
  colormaps). Draw at final size: column figures 3.25 in wide, `figure*`
  6.75 in. Save with `style.save` (PDF + PNG preview).
- Metrics are over fluid cells only, in physical units (m/s) unless a column
  says otherwise (the rollout metrics are dimensionless: velocities / u_ref,
  lengths / H, as in `scripts/surrogate_comparison`). Relative L2 is `||pred - true|| / ||true||` per snapshot,
  then averaged.
- Reuse the existing helpers: `scripts/utils/eval_common.py` (model and data
  loading) and `neural_surrogates.generator_evaluation` (profiles, spectra,
  W1, divergence, diversity).
