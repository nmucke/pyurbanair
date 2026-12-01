# Handover: SCALES generator and Barcelona rollouts on Snellius (2026-11-28)

The local RTX 3090 fails any sustained GPU job: random `unspecified launch
failure`, `illegal memory access`, cuBLAS/cuDNN `EXECUTION_FAILED`, even in a
plain PyTorch stress test. Three GPU runs therefore move to Snellius. Their raw
outputs come back to the local machine, where scoring, figures and tables run
on the CPU.

| # | Script | What | Local status |
|---|---|---|---|
| 1 | `compute_fm.py` | Spin-up generator on the 10 UrbanTALES test trajectories, decoded in **local_blend** | trajectories 0-3 done locally, then GPU crash; rerun all 10 |
| 2 | `compute_fm_ensemble.py` | Generator vs the uDALES seed ensemble, decoded in **local_blend** | nothing usable; run all |
| 3 | `compute_rollout.py`, stage `rollouts` | 50-step rollouts on the 5 Barcelona test trajectories, all 8 models | the 2 fine-tuned SCALES models are new; the other 6 are rerun so one run holds all |

The 8 Barcelona models (`rollout.setups.barcelona` in `configs/scales.yaml`),
in two `run_models.py` groups by training data:

| Display name | Folder | Group |
|---|---|---|
| SCALES (zero-shot) | `model_weights/dft_b_realistic` | pyudales_realistic |
| SCALES-S (zero-shot) | `model_weights/dft_s_realistic` | pyudales_realistic |
| Local-FNO (zero-shot) | `model_weights/local_fno_realistic` | pyudales_realistic |
| SSRolling (zero-shot) | `model_weights/ssrolling_realistic` | pyudales_realistic |
| SCALES (fine-tuned) | `model_weights/dft_b_barcelona` | pyudales_barcelona_finetune |
| SCALES-S (fine-tuned) | `model_weights/dft_s_barcelona` | pyudales_barcelona_finetune |
| Local-FNO (fine-tuned) | `model_weights/local_fno_barcelona` | pyudales_barcelona_finetune |
| SSRolling (fine-tuned) | `model_weights/ssrolling_barcelona` | pyudales_barcelona_finetune |

## 1. Code on Snellius

- **Repo:** the Snellius clone on branch `dev`, pulled to at least `418e9e34`
  (2026-11-27). The scripts need `configs/comparison.yaml` `model_defaults`
  and `local_blend` decoding in `tadpole_latent_flow.py`, both on `dev`. Local
  libs, scripts and configs match `origin/dev`.
- **`papers/` is git-ignored**, so `papers/SCALES_experiments` must be copied
  over by hand. The local copy holds two changes not seen on Snellius before:
  - `decode_spatial_mode: local_blend` in the `generator` and
    `generator_ensemble` blocks of `configs/scales.yaml`, applied by
    `set_decode_mode` (`compute_ae.py`) in both generator scripts;
  - the two fine-tuned SCALES models in `rollout.setups.barcelona`.

  From the local repo root:
  ```bash
  rsync -a --exclude results --exclude __pycache__ \
      papers/SCALES_experiments/ snellius:<snellius repo>/papers/SCALES_experiments/
  ```
- **Environment:** `pixi install -e cuda` once on a login node (the `snellius`
  env has CPU-only torch).

## 2. Data and weights on Snellius

Paths in `scales.yaml` are relative to the repo root: `model_weights/...`,
`training_data/...`. On Snellius they live in `/projects/prjs2304/urbanair/`.
Check that the repo's `model_weights/` and `training_data/` resolve there
(symlinks), or pass absolute paths.

- **Weights:** the 8 folders above and `lg_b_realistic` (the generator, with
  its own copy of the size-B autoencoder).
- **Data:**
  - `training_data/pyudales_realistic`, split `test`: 10 trajectories (generator);
  - `training_data/pyudales_realistic_seed_ensemble`: the 63-64 uDALES members
    per geometry (ensemble run), plus its `config.yaml`;
  - `training_data/pyudales_barcelona_finetune_test`: 5 trajectories of 720
    frames (rollouts).

## 3. Overrides for Snellius

Every script reads `papers/SCALES_experiments/configs/scales.yaml`. Override
on the command line:

| Key | Local value | Snellius value |
|---|---|---|
| `generator.bulk_dir` | `/export/scratch2/.../fm-statistics/latents` | `$OUT/fm-statistics/latents` |
| `generator_ensemble.cache_dir` | `/export/scratch2/.../fm_ensemble` | `$OUT/fm_ensemble_cache` |
| `rollout.bulk_dir` | `/export/scratch2/.../step-rollout` | `$OUT/step-rollout` |
| `generator.gpu_lock`, `generator_ensemble.gpu_lock`, `rollout.gpu_lock` | `.temp/scales_campaign/gpu.lock` | `null` (one job per GPU) |
| `generator.stages` | `[trajectories, barcelona, timing, summarize]` | `[trajectories, barcelona, summarize]` |
| `rollout.stages` | `[rollouts, score, skill]` | `[rollouts]` |
| `rollout.setups.realistic` | present | delete: `~rollout.setups.realistic` |

with `OUT=/projects/prjs2304/urbanair/scales_campaign_2026-11-28`. On
`/projects` the outputs survive the job; `/scratch-shared` is purged.

- **No `timing` stage on Snellius.** The paper quotes RTX 3090 costs; A100
  timings are not comparable. `summarize` runs without `timing.json`.
- **Rollouts only.** Scoring (`score`, `skill`) runs locally on the CPU.
- **`results_dir`** stays `papers/SCALES_experiments/results` (repo-relative).
- **Start empty.** Every script skips outputs that already exist, so the
  results folders must not hold earlier files.

## 4. Jobs

`job_scripts/snellius/compare_surrogates_gpu.slurm` is the template:
partition `gpu_a100`, account `tdsei19851`, 1 GPU, 18 CPUs,
`source job_scripts/snellius/env.sh`, then `pixi run -e cuda -- ...`. Write
three job files next to it, or one generic file that takes the script as
`$1`. Do not commit them. Set `OMP_NUM_THREADS=8` inside the job, after
`env.sh`, which sets it to 1.

| Job | Command (after the overrides of section 3) | Wall time |
|---|---|---|
| fm | `python papers/SCALES_experiments/compute_fm.py` | 3090: ~21 min per trajectory (local_blend) -> ~3.5 h; ask 8 h |
| fm_ensemble | `python papers/SCALES_experiments/compute_fm_ensemble.py` | unknown with local_blend; ask 12 h |
| rollouts | `python papers/SCALES_experiments/compute_rollout.py` | 8 models x 5 x 50 steps; ask 4 h |

All three scripts resume, so a job that times out continues where it stopped
when resubmitted. Run a quick check first, e.g. `compute_fm.py
generator.max_trajectories=1` on an interactive GPU node, then delete its
output before the full run.

## 5. What to copy back

All raw outputs, about 55 GB. Local `/export/scratch2` has only ~54 GB free,
so land everything on `/export/scratch1` (~139 GB free), for example in
`/export/scratch1/ntm/scales_campaign_snellius/`:

| Snellius | Size | Content |
|---|---|---|
| `<repo>/papers/SCALES_experiments/results/fm/` | ~0.1 GB | per-trajectory statistics, slices, `summary.json`, `pooled.nc` |
| `$OUT/fm-statistics/latents/` | ~0.4 GB | latent token moments |
| `<repo>/papers/SCALES_experiments/results/fm_ensemble/` | ~0.1 GB | per-geometry metrics, conditioning sweeps |
| `$OUT/fm_ensemble_cache/` | ~15 GB | generated draws and AE reconstructions (`.npy`), the raw states |
| `<repo>/papers/SCALES_experiments/results/rollout/barcelona/` | small | run dir: `config.yaml`, `models.yaml`; its `rollouts` is a symlink, copy it with `rsync -a` (not `-L`) |
| `$OUT/step-rollout/barcelona/rollouts/<label>/sample_NNNN.nc` | ~4.5 GB per model, ~36 GB | the raw rollout states (u, v, w, leads 1-50 from frame 1) |

Locally, the old local-mode generator results are kept in
`results/fm_local_decode/`, `results/fm_ensemble_local_decode/` and the
`*_local_decode` folders on scratch2. The partial local_blend run
(trajectories 0-3) is in `results/fm/`; replace it with the Snellius run.

## 6. Prompt for the Claude Code session on Snellius

> You are in the pyurbanair repo on Snellius. Read `AGENTS.md`,
> `docs/job_scripts.md` and `papers/SCALES_experiments/HANDOVER_snellius.md`
> (this file; read all of it), and the module docstrings of
> `compute_fm.py`, `compute_fm_ensemble.py` and `compute_rollout.py`.
>
> Goal: run three GPU jobs and leave their raw outputs on `/projects`. The
> three jobs are the generator evaluation (`compute_fm.py`), the generator
> vs uDALES seed-ensemble evaluation (`compute_fm_ensemble.py`), both
> decoded in `local_blend`, and the 50-step Barcelona rollouts of the 8
> models of `rollout.setups.barcelona` (`compute_rollout.py`, stage
> `rollouts` only). The local GPU is broken. Scoring and plotting happen
> locally afterwards, so do not run `score`, `skill`, `timing`, any `plot_*`
> script, or anything that writes into `manuscripts/`.
>
> Steps:
> 1. Check that the repo is on `dev` at or after `418e9e34`, and that
>    `papers/SCALES_experiments` exists with `decode_spatial_mode:
>    local_blend` in both generator blocks of `configs/scales.yaml` and the
>    two fine-tuned SCALES entries in `rollout.setups.barcelona`. If either
>    is missing, stop and report: it must be copied from the local machine.
> 2. Check that every model folder and data folder of section 2 resolves
>    from the repo root. Report any that are missing; do not train or
>    download anything.
> 3. Make sure `pixi install -e cuda` is done (login node).
> 4. On an interactive GPU node (or a 30-minute job), run `compute_fm.py`
>    with the section 3 overrides and `generator.max_trajectories=1` until
>    the first source of trajectory 0 completes. This proves loading, data
>    paths and local_blend decoding. Then stop it and delete what it wrote.
> 5. Write the three job files of section 4 (not committed) and submit
>    them. The jobs are independent, so run them in parallel if the queue
>    allows. Use the section 3 overrides exactly; outputs go to
>    `OUT=/projects/prjs2304/urbanair/scales_campaign_2026-11-28` and the
>    repo's `papers/SCALES_experiments/results/`, which must not hold
>    earlier outputs.
> 6. Monitor the jobs. If one times out, resubmit it unchanged: the scripts
>    resume. If one fails, read its log, fix only environment or path
>    problems, and report anything else instead of changing the analysis
>    code.
> 7. When all three have finished, check completeness:
>    - `results/fm/traj/traj_00..09.nc`, `summary.json` and `pooled.nc`;
>    - `results/fm_ensemble/sample_*.json` for every seed-ensemble sample,
>      plus `cond_0000.nc` and `cond_0003.nc`;
>    - `$OUT/step-rollout/barcelona/rollouts/<label>/sample_0000..0004.nc`
>      for all 8 labels (`dft_b_realistic`, `dft_s_realistic`,
>      `local_fno_realistic`, `ssrolling_realistic`, `dft_b_barcelona`,
>      `dft_s_barcelona`, `local_fno_barcelona`, `ssrolling_barcelona`),
>      each with 50 leads.
>
>    Then report each job's ID, wall time and GPU type, the output paths
>    with their sizes, and the exact `rsync` commands for copying them to
>    `/export/scratch1/ntm/scales_campaign_snellius/` on the local machine
>    (section 5).
>
> Do not commit, push or change git state. Do not edit vendored code or
> `configs/` outside `papers/`.

## 7. Second round (2026-11-29)

Round 1 finished `compute_fm.py` and the 50-step rollouts; `compute_fm_ensemble.py`
failed because the seed ensemble was missing. It is now at
`/projects/prjs2304/urbanair/training_data/pyudales_realistic_seed_ensemble`
(10 samples, 63-64 members, 1276 member files, verified byte-identical).

New in `papers/SCALES_experiments` (synced 2026-11-29):
- `decode_spatial_mode` option for the autoencoder in `compute_ae.py` and
  `compute_ae_fields.py` (config blocks `autoencoder`, `autoencoder_fields`;
  null = trained mode). `compute_rollout_extra.py` (stage `generated`) and
  `compute_vis3d.py` (stage `generator`) now decode the generator in
  `generator.decode_spatial_mode` (local_blend), and `compute_vis3d.py`
  (stage `autoencoder`) in `autoencoder_fields.decode_spatial_mode`.
- `rollout_extra.setups.barcelona.models` gained `SCALES (fine-tuned)` and
  `SCALES-S (fine-tuned)` for the long (718-step) Barcelona rollouts.
- The uDALES reductions the `rollout_extra` stages read, `truth/` of both
  setups, are copied to `$OUT/step-analysis/{realistic,barcelona}/truth/`.

| Job | What | Ask |
|---|---|---|
| A | `compute_fm_ensemble.py` (seed ensemble, local_blend) | 12 h |
| B | `compute_ae.py` local_blend and local at 12 snapshots, then `compute_ae_fields.py` local_blend | 6 h |
| C | `compute_rollout_extra.py` stage `long`, Barcelona, the two fine-tuned SCALES models only | 6 h |
| D | `compute_rollout_extra.py` stage `generated` (generator-initialised rollouts, local_blend) | 8 h |
| E | `compute_vis3d.py` stages `generator`, `autoencoder` (local_blend) | 2 h |

The exact commands are in the prompt below.

### Prompt for the Claude Code session on Snellius

> You are in the pyurbanair repo on Snellius (~/pyurbanair). Read AGENTS.md,
> docs/job_scripts.md and papers/SCALES_experiments/HANDOVER_snellius.md (all
> of it, sections 1-7), and the module docstrings of
> papers/SCALES_experiments/compute_fm_ensemble.py, compute_ae.py,
> compute_ae_fields.py, compute_rollout_extra.py and compute_vis3d.py.
>
> Do not commit, push or change git state. The repo is on feat/paris-case
> with staged changes for other work and paris_udales jobs: leave the
> branch, the index and those jobs alone (the branch contains 418e9e34,
> which is all the SCALES scripts need). Do not edit code; fix only
> environment or path problems and report anything else. Do not run score,
> skill, timing, cost, summarize or plot_* stages/scripts, or anything that
> writes into manuscripts/.
>
> Every job: partition gpu_a100, account tdsei19851, 1 GPU, 18 CPUs; template
> job_scripts/snellius/compare_surrogates_gpu.slurm; `source
> job_scripts/snellius/env.sh`, then `export OMP_NUM_THREADS=8`, then
> `pixi run -e cuda -- python ...`. Write the job files next to the existing
> scales_*.slurm (not committed). OUT=/projects/prjs2304/urbanair/scales_campaign_2026-11-28.
> P=papers/SCALES_experiments. Before submitting, check that every model,
> data and truth folder the jobs read resolves from the repo root, that
> $P/results_local_blend, $P/results_local12, $P/results/fm_ensemble and
> $P/results/vis3d do not exist yet, and that $OUT/step-analysis holds only
> the two truth/ folders (the scripts skip existing outputs).
>
> Job A, seed ensemble (resubmit job_scripts/snellius/scales_fm_ensemble.slurm
> if it has exactly these overrides):
>     python $P/compute_fm_ensemble.py \
>       generator_ensemble.cache_dir=$OUT/fm_ensemble_cache \
>       generator_ensemble.gpu_lock=null
>
> Job B, autoencoder accuracy and field planes (three calls in one job, in
> this order):
>     python $P/compute_ae.py results_dir=$P/results_local_blend \
>       autoencoder.decode_spatial_mode=local_blend \
>       autoencoder.datasets.urbantales.snapshots_per_trajectory=12 \
>       autoencoder.datasets.barcelona.snapshots_per_trajectory=12 \
>       autoencoder.gpu_lock=null
>     python $P/compute_ae.py results_dir=$P/results_local12 \
>       autoencoder.datasets.urbantales.snapshots_per_trajectory=12 \
>       autoencoder.datasets.barcelona.snapshots_per_trajectory=12 \
>       autoencoder.gpu_lock=null
>     python $P/compute_ae_fields.py results_dir=$P/results_local_blend \
>       autoencoder_fields.decode_spatial_mode=local_blend
>
> Job C, long Barcelona rollouts of the fine-tuned SCALES models only:
>     python $P/compute_rollout_extra.py rollout_extra.bulk_dir=$OUT/step-analysis \
>       rollout_extra.gpu_lock=null 'rollout_extra.stages=[long]' \
>       '~rollout_extra.setups.realistic' \
>       '~rollout_extra.setups.barcelona.models.SCALES' \
>       '~rollout_extra.setups.barcelona.models.Local-FNO' \
>       '~rollout_extra.setups.barcelona.models.SSRolling'
>   Check with `--cfg job` first that rollout_extra.setups holds only
>   barcelona with the models "SCALES (fine-tuned)" and "SCALES-S (fine-tuned)".
>
> Job D, generator-initialised rollouts (both setups):
>     python $P/compute_rollout_extra.py rollout_extra.bulk_dir=$OUT/step-analysis \
>       rollout_extra.gpu_lock=null 'rollout_extra.stages=[generated]'
>
> Job E, 3D fields:
>     python $P/compute_vis3d.py 'vis3d.stages=[generator,autoencoder]' \
>       autoencoder_fields.decode_spatial_mode=local_blend vis3d.gpu_lock=null
>
> Run the jobs in parallel if the queue allows; all resume, so resubmit a
> timed-out job unchanged. Confirm from the logs or outputs that B (first and
> third call), D and E decoded in local_blend: compute_ae writes spatial_mode
> to results_local_blend/ae/<model>/model.json; compute_vis3d records
> spatial_mode in its .nc attrs.
>
> When all have finished, check completeness:
> - A: $P/results/fm_ensemble/sample_0000..0009.json and .nc, cond_0000.nc,
>   cond_0003.nc, summary.json; draws in $OUT/fm_ensemble_cache/;
> - B: $P/results_local_blend/ae/tadpole_ae_{b,s}_realistic/{urbantales,barcelona}/
>   traj_XX.nc (10 and 5) + summary.json + model.json (spatial_mode
>   local_blend); the same under $P/results_local12/ae/ (spatial_mode local);
>   $P/results_local_blend/ae_fields/{realistic,barcelona}/traj_XX_B.nc for
>   every trajectory and traj_XX_S.nc for realistic 0, 3 and barcelona 0, 1;
> - C: "$OUT/step-analysis/barcelona/SCALES (fine-tuned)/traj_00..04.nc" and
>   the same for "SCALES-S (fine-tuned)";
> - D: $OUT/step-analysis/realistic/generated__SCALES_draw{0,1}/traj_00..09.nc,
>   $OUT/step-analysis/barcelona/generated__SCALES_draw0/traj_00..01.nc, and
>   both generated_init/ folders;
> - E: $P/results/vis3d/generator_realistic_traj_03.nc,
>   ae_realistic_traj_03.nc, ae_barcelona_traj_00.nc.
>
> Then report each job's ID, wall time and state, the output paths with
> sizes, and the exact rsync commands (paths with spaces quoted) to copy
> them to my local machine (`snellius` is my ssh alias there; run them from
> the local repo root /export/scratch1/ntm/pyurbanair). Do not include rollout
> checkpoint or temporary files:
> - $P/results/fm_ensemble/ -> papers/SCALES_experiments/results/fm_ensemble/
> - $OUT/fm_ensemble_cache/ -> /export/scratch2/ntm/scales_campaign/fm_ensemble/
> - $P/results_local_blend/ and $P/results_local12/ -> papers/SCALES_experiments/
> - the C and D folders -> /export/scratch2/ntm/scales_campaign/step-analysis/<setup>/
> - $P/results/vis3d/*.nc -> papers/SCALES_experiments/results/vis3d/
