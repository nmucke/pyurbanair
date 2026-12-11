"""Time-stepper rollouts of SCALES and the published baselines, for the SCALES paper.

Config: configs/scales.yaml, block `rollout` (and `device`, `split`,
`autoencoder.wall_distance_edges_m`).

    pixi run -e cuda --as-is python papers/SCALES_experiments/compute_rollout.py
    # only the CPU scoring of rollouts already on disk
    pixi run -e dev --as-is python papers/SCALES_experiments/compute_rollout.py 'rollout.stages=[score]'

The script takes the campaign's GPU flock itself (`rollout.gpu_lock`), per
trajectory and model group; do not wrap it in flock(1).

For each setup of `rollout.setups` this runs the surrogate-comparison pipeline
of scripts/surrogate_comparison on every trajectory of `split` in the setup's
`data_dir`.

Stage `rollouts`: run_models.py rolls every model out `rollout.max_steps` lead
steps from the same start frame (frame 1: Local-FNO and SSRolling take two
input frames; each model starts from its own last true frames up to it). The
run-level settings are `rollout.inlet_turbulence` (the truth run's uDALES
inlet turbulence in mode replace, in place of each model's own fluctuations
about its y-mean where the new inflow reached; the same for every model) and
`rollout.periodic_y` (every model y-periodic). Only models whose rollout is
missing are run, so a changed setting is rerun by moving their rollouts away.
run_models.py refuses models trained on different
data, so the models are run in groups by training-data folder (on Barcelona:
the zero-shot UrbanTALES models, then the fine-tuned ones), one trajectory and
group per call under the GPU lock; a trajectory whose rollouts exist is
skipped (resumable).

Stage `score`: per trajectory (cached, `rollout.workers` processes),
compute_metrics.py's scoring (its `_score_sample`: every curve and window
statistic of metrics_reference.pdf) plus the reductions below; then
compute_metrics.py's pooled metrics.yaml / metrics.nc over all trajectories.

Outputs, in `{results_dir}/rollout/<setup>/` (a comparison run dir, readable by
scripts/surrogate_comparison/{compute_metrics,make_tables}.py):
  config.yaml, models.yaml   the resolved comparison config (all models;
                             `display_names` label -> name, `regimes` label ->
                             pre-trained / zero-shot / fine-tuned) and the
                             per-label model info (n_parameters,
                             seconds_per_step: inference time per lead on the
                             GPU averaged over the trajectories)
  rollouts -> {bulk_dir}/<setup>/rollouts
                             run_models.py's full rollout fields,
                             rollouts/<label>/sample_<NNNN>.nc (u, v, w; time
                             = the corpus times of leads 1..N; attrs start,
                             inlet_turbulence_*, periodic_y)
  metrics.yaml, metrics.nc, metrics_reference.pdf
                             compute_metrics.py's (trajectory means)
  per_sample/sample_<NNNN>.nc
                             one trajectory, dims source (labels,
                             persistence, truth) x lead (x ...), NaN where a
                             source has no value:
    every compute_metrics.py curve (rmse, acc, rmse_<c>, acc_<c>,
    rmse_pedestrian, acc_pedestrian, vorticity_rmse, divergence_rms, tke,
    integral_length; dimensionless), spectrum_<u,w> (source, lead, kh: k_y H on
    this trajectory's own wavenumbers; / (u_ref^2 H)), profile_<mean_u,tke,uw>
    (source, z), and:
    rel_l2           ||û - u|| / ||u|| over the fluid cells and components
    rmse_level       (source, lead, z) RMSE / u_ref of the fluid cells of each level
    rmse_wall        (source, lead, wall_bin) RMSE / u_ref of the fluid cells
                     below the canopy top k_c by distance to the nearest solid
                     cell centre, right-closed bins `autoencoder.wall_distance_edges_m`
                     (+ a last bin to infinity; coords wall_lo, wall_hi in m)
    ped_mean_speed_rmse, ped_tke_rmse (source)
                     RMSE over the pedestrian-level fluid cells of the window
                     time mean of |u| (/ u_ref) and of the resolved TKE about the
                     source's own time mean (/ u_ref^2)
    attrs: the reference scales H, u_ref, T, k_c, z_c, the geometry, grid,
    inflow speed / angle over the window, seen_in_training, the scalar window
    statistics of compute_metrics.py (stat_<name>_<label>) and stable_<label>
  skill/sample_<NNNN>.nc     stage `skill`, per trajectory, dims source
                             (labels, persistence, timemean: the uDALES mean
                             over every stored frame as a constant
                             prediction) x lead:
    nrmse, nrmse_ped RMSE over u, v, w on the fluid cells (all / the
                     pedestrian level) in % of U_in, the mean of the
                     param file's velocity_magnitude over the trajectory
    acc_full, acc_ped_full
                     anomaly correlation about the full-trajectory uDALES mean
                     (NaN for timemean)
    profile_<mean_u,tke,uw>_<first,second> (z)
                     uDALES window profiles of the first / second half of
                     the window (m/s, m2/s2): the floor of the profile panels
    attrs u_in, floor_ped_speed_ms (RMSE between the time-mean |u| at the
    pedestrian level of the two window halves)
  ../training.json           stage `skill`: training facts of every model
                             folder (compute_rollout.training_facts)
  slices/sample_<NNNN>.nc    the trajectories of `figure_samples` only:
    speed (source: truth, labels, persistence; lead: `slice_leads`; level; y; x)
                     |u| (m/s) at `metrics.pedestrian_level` and the first
                     cell centre above the tallest building
    speed_xz (source, lead, height, x)
                     |u| in the x-z plane through the tallest building
    mean_speed_ped (source, y, x)
                     window time mean of |u| at the pedestrian level
    fluid, fluid_xz; attrs y_vertical_m, inflow_angle_deg, geometry
"""

from __future__ import annotations

import multiprocessing as mp
import os
import pathlib
import shutil
import sys
from typing import Any

import hydra
import numpy as np
import xarray as xr
import yaml
from omegaconf import DictConfig, OmegaConf

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "utils"))
sys.path.insert(0, str(REPO / "scripts" / "surrogate_comparison"))

PERSISTENCE, TRUTH = "persistence", "truth"
VELOCITY = ("u", "v", "w")


# ---------------------------------------------------------------------------
# Configs
# ---------------------------------------------------------------------------


def model_entries(cfg: DictConfig, name: str) -> list[dict[str, str]]:
    """The setup's models as dicts name, dir, regime, label (run_models.py's
    rollout label: the folder name) and group (training-data folder name)."""
    import run_models

    entries = [dict(e) for e in cfg.rollout.setups[name].models]
    dirs = [str(e["dir"]) for e in entries]
    labels = list(run_models._labels(dirs, [None] * len(dirs)))
    for e, label in zip(entries, labels):
        e["label"] = label
        e["group"] = training_data(e["dir"])
        e.setdefault("regime", "pre-trained")
    return entries


def training_data(model_dir: str) -> str:
    """The training-data folder name of a model (run_models.py's grouping)."""
    train_cfg = OmegaConf.load(pathlib.Path(model_dir) / "config.yaml")
    return pathlib.Path(str(OmegaConf.select(train_cfg, "dataset.root_dir"))).name


def comparison_config(
    cfg: DictConfig, name: str, group: str | None = None
) -> DictConfig:
    """configs/comparison.yaml set up for setup `name` of `cfg.rollout.setups`:
    every model of the setup, or only those trained on `group` (a training-data
    folder name; run_models.py needs models of one group per call)."""
    rollout, setup = cfg.rollout, cfg.rollout.setups[name]
    entries = [
        e for e in model_entries(cfg, name) if group is None or e["group"] == group
    ]
    base = OmegaConf.load(REPO / "configs" / "comparison.yaml")
    base.pop("defaults")
    merged = OmegaConf.merge(
        base,
        {
            "paths": {
                "results_dir": str(pathlib.Path(cfg.results_dir) / "rollout" / name)
            },
            "device": cfg.device,
            "split": cfg.split,
            "data_dir": setup.data_dir,
            "models": [e["dir"] for e in entries],
            "sample_indices": None,
            "max_steps": rollout.max_steps,
            "inlet_turbulence": OmegaConf.to_container(rollout.inlet_turbulence),
            "periodic_y": rollout.periodic_y,
            "display_names": {e["label"]: e["name"] for e in entries},
            "metrics": {
                **OmegaConf.to_container(rollout.metrics),
                "solver_seconds_per_step": setup.solver_seconds_per_step,
            },
            "figures": {"sample": setup.figure_samples[0]},
        },
    )
    assert isinstance(merged, DictConfig)
    merged.regimes = {e["label"]: e["regime"] for e in entries}
    return merged


def run_dir_of(cfg: DictConfig, name: str) -> pathlib.Path:
    return pathlib.Path(cfg.results_dir) / "rollout" / name


def num_samples(cfg: DictConfig, name: str) -> int:
    data_dir = pathlib.Path(cfg.rollout.setups[name].data_dir)
    return len(sorted((data_dir / "state" / cfg.split).glob("sample_*.nc")))


# ---------------------------------------------------------------------------
# Stage rollouts
# ---------------------------------------------------------------------------


def run_rollouts(cfg: DictConfig, name: str) -> None:
    """Every model of setup `name` on every trajectory, one (trajectory,
    training-data group) per run_models.py call under the GPU lock; writes the
    run dir's config.yaml and models.yaml."""
    import run_models
    from compute_ae import gpu_lock

    run_dir = run_dir_of(cfg, name)
    bulk = pathlib.Path(cfg.rollout.bulk_dir) / name
    (bulk / "rollouts").mkdir(parents=True, exist_ok=True)
    run_dir.mkdir(parents=True, exist_ok=True)
    link = run_dir / "rollouts"
    if not link.is_symlink():
        link.symlink_to(bulk / "rollouts", target_is_directory=True)
    entries = model_entries(cfg, name)
    groups = list(dict.fromkeys(e["group"] for e in entries))
    samples = list(range(num_samples(cfg, name)))
    lock = None if cfg.rollout.gpu_lock is None else str(cfg.rollout.gpu_lock)
    for sample in samples:
        for group in groups:
            group_entries = [e for e in entries if e["group"] == group]
            info = bulk / "models" / f"{group}_{sample:04d}.yaml"
            known = yaml.safe_load(info.read_text()) if info.exists() else {}
            # Only the models whose rollout (or record) is missing are run.
            todo = [
                e
                for e in group_entries
                if e["label"] not in known
                or not (
                    bulk / "rollouts" / e["label"] / f"sample_{sample:04d}.nc"
                ).exists()
            ]
            if not todo:
                continue
            sub = comparison_config(cfg, name, group)
            sub.models = [e["dir"] for e in todo]
            sub.display_names = {e["label"]: e["name"] for e in todo}
            tmp = bulk / "tmp" / f"{group}_{sample:04d}"
            sub.paths.results_dir = str(tmp)
            sub.sample_indices = [sample]
            print(
                f"== {name} sample {sample}: {[e['label'] for e in todo]}", flush=True
            )
            with gpu_lock(lock):
                run_models.run(sub)
                _empty_cache()
            for e in todo:
                dest = bulk / "rollouts" / e["label"] / f"sample_{sample:04d}.nc"
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(tmp / "rollouts" / e["label"] / dest.name), dest)
            known.update(yaml.safe_load((tmp / "models.yaml").read_text()))
            info.parent.mkdir(parents=True, exist_ok=True)
            info.write_text(yaml.safe_dump(known, sort_keys=False))
            shutil.rmtree(tmp)
    write_run_config(cfg, name)


def write_run_config(cfg: DictConfig, name: str) -> None:
    """config.yaml (all models, all trajectories) and models.yaml (per label,
    seconds_per_step averaged over the trajectories) of the run dir."""
    run_dir = run_dir_of(cfg, name)
    bulk = pathlib.Path(cfg.rollout.bulk_dir) / name
    entries = model_entries(cfg, name)
    samples = list(range(num_samples(cfg, name)))
    full = comparison_config(cfg, name)
    full.sample_indices = samples
    OmegaConf.save(full, run_dir / "config.yaml", resolve=True)
    models: dict[str, Any] = {}
    for e in entries:
        per = []
        for sample in samples:
            path = bulk / "models" / f"{e['group']}_{sample:04d}.yaml"
            per.append(yaml.safe_load(path.read_text())[e["label"]])
        entry = dict(per[0])
        entry["seconds_per_step"] = float(np.mean([p["seconds_per_step"] for p in per]))
        entry["seconds_per_step_per_sample"] = [p["seconds_per_step"] for p in per]
        models[e["label"]] = entry
    (run_dir / "models.yaml").write_text(yaml.safe_dump(models, sort_keys=False))


def _empty_cache() -> None:
    import torch

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Reductions (pure numpy, tested)
# ---------------------------------------------------------------------------


def plane_row(fluid: np.ndarray) -> int:
    """y index of the x-z plane through the tallest building: the rows holding
    the highest roof, and of those the one with the most building cells."""
    solid = ~fluid
    roof = solid.shape[0] - np.argmax(solid[::-1], axis=0)  # (y, x) roof level
    roof[~solid.any(axis=0)] = 0
    rows = np.flatnonzero(roof.max(axis=1) == roof.max())
    return int(rows[np.argmax(solid[:, rows].sum(axis=(0, 2)))])


def level_rmse(err2: np.ndarray, fluid: np.ndarray) -> np.ndarray:
    """(T, z) RMSE over the fluid cells of each level of the (T, z, y, x)
    squared error summed over the 3 components (NaN on an all-solid level)."""
    count = fluid.sum(axis=(1, 2))
    total = np.where(fluid, err2, 0.0).sum(axis=(2, 3), dtype=np.float64)
    with np.errstate(all="ignore"):
        return np.sqrt(total / (3 * count))


def binned_rmse(
    err2: np.ndarray, bins: np.ndarray, mask: np.ndarray, nbins: int
) -> np.ndarray:
    """(T, nbins) RMSE over the cells of `mask` in each bin (`bins`: the bin
    index of every cell) of the (T, z, y, x) component-summed squared error."""
    idx = bins[mask]
    count = np.bincount(idx, minlength=nbins).astype(float)
    out = np.empty((len(err2), nbins))
    for t, e in enumerate(err2):
        total = np.bincount(idx, weights=e[mask].astype(np.float64), minlength=nbins)
        with np.errstate(all="ignore"):
            out[t] = np.sqrt(total / (3 * count))
    return out


def relative_l2(pred: np.ndarray, truth: np.ndarray, fluid: np.ndarray) -> np.ndarray:
    """(T,) ||pred - truth|| / ||truth|| over the fluid cells and components of
    (T, 3, z, y, x) fields."""
    err = np.where(fluid, ((pred - truth) ** 2).sum(axis=1), 0.0).sum(
        axis=(1, 2, 3), dtype=np.float64
    )
    ref = np.where(fluid, (truth**2).sum(axis=1), 0.0).sum(
        axis=(1, 2, 3), dtype=np.float64
    )
    return np.sqrt(err / ref)


def masked_rmse(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float:
    return float(np.sqrt(np.mean((a[mask] - b[mask]) ** 2, dtype=np.float64)))


def pedestrian_stats(fields: np.ndarray, level: int) -> dict[str, np.ndarray]:
    """Window time mean of |u| and resolved TKE about the own time mean at one
    level of (T, 3, z, y, x) fields: (y, x) each."""
    plane = fields[:, :, level].astype(np.float64)
    speed = np.sqrt((plane**2).sum(axis=1))
    tke = 0.5 * plane.var(axis=0).sum(axis=0)
    return {"mean_speed": speed.mean(axis=0), "tke": tke}


# ---------------------------------------------------------------------------
# Stage score
# ---------------------------------------------------------------------------


def _source_fields(
    run_dir: pathlib.Path, label: str, sample: int, n: int, window: np.ndarray
) -> np.ndarray:
    if label == PERSISTENCE:
        return np.broadcast_to(window[0], (n, *window.shape[1:]))
    import compute_metrics

    return compute_metrics._read_rollout(
        compute_metrics._rollout_file(run_dir, label, sample), n
    )


def score_sample(args: tuple[dict, str, int]) -> str:
    """per_sample/sample_<NNNN>.nc (and the slices of a figure trajectory) of
    one trajectory; returns its path."""
    cfg_dict, name, sample = args
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    import compute_metrics
    from compute_ae import distance_bins, wall_distance
    from eval_common import comparison_config as load_comparison
    from eval_common import grid_spacing, load_states, open_dataset
    from plot_ae_fields import seen_in_training

    cfg = OmegaConf.create(cfg_dict)
    run_dir = run_dir_of(cfg, name)
    out = run_dir / "per_sample" / f"sample_{sample:04d}.nc"
    setup = cfg.rollout.setups[name]
    figure = sample in [int(s) for s in setup.figure_samples]
    slice_out = run_dir / "slices" / f"sample_{sample:04d}.nc"
    if out.exists() and (not figure or slice_out.exists()):
        return str(out)
    comp = load_comparison(run_dir)
    models = yaml.safe_load((run_dir / "models.yaml").read_text())
    labels = list(models)
    train_cfg = OmegaConf.load(
        pathlib.Path(models[labels[0]]["model_dir"]) / "config.yaml"
    )
    data = open_dataset(train_cfg, comp.data_dir, comp.split, sdf_features="none")
    n = int(cfg.rollout.max_steps)
    n_all = len(comp.sample_indices)
    with xr.open_dataset(
        compute_metrics._rollout_file(run_dir, labels[0], sample)
    ) as ds:
        start = int(ds.attrs["start"])
    pdf_leads = sorted(
        {lead if lead > 0 else n + 1 + lead for lead in comp.metrics.snapshot_leads}
        & set(range(1, n + 1))
    )
    ctx = {
        "n": n,
        "pdf_leads": pdf_leads,
        "pedestrian": int(comp.metrics.pedestrian_level),
        "max_values": int(comp.metrics.max_pdf_values),
        "pdf_share": int(comp.metrics.max_pdf_values) // n_all,
    }
    score = compute_metrics._score_sample(run_dir, labels, data, sample, ctx)
    cache = pathlib.Path(cfg.rollout.bulk_dir) / name / "scores"
    cache.mkdir(parents=True, exist_ok=True)
    import pickle

    with open(cache / f"sample_{sample:04d}.pkl", "wb") as f:
        pickle.dump(score, f)

    # Own reductions -------------------------------------------------------
    ref = score["reference"]
    u_ref, k_c = float(ref["u_ref"]), int(ref["k_c"])
    velocity = [list(data.state_vars).index(v) for v in VELOCITY]
    window = load_states(data, sample, range(start, start + n + 1))[:, velocity]
    truth = window[1:]
    fluid = data.geometry_for(sample).numpy().astype(bool)
    spacing = grid_spacing(data, sample)
    ped = ctx["pedestrian"]
    edges = np.array([*cfg.autoencoder.wall_distance_edges_m, np.inf], float)
    nb = len(edges) - 1
    bins = distance_bins(wall_distance(fluid, spacing), edges)
    canopy = fluid.copy()
    canopy[k_c:] = False
    sources = [*labels, PERSISTENCE]
    truth_ped = pedestrian_stats(truth, ped)
    pmask = fluid[ped]
    roof = int(np.nonzero(~fluid.all(axis=(1, 2)))[0].max()) + 1
    levels = [ped, min(roof, fluid.shape[0] - 1)]
    row = plane_row(fluid)
    slice_leads = [int(lead) for lead in cfg.rollout.slice_leads if int(lead) <= n]
    li = [lead - 1 for lead in slice_leads]

    def speed(a: np.ndarray) -> np.ndarray:
        return np.sqrt((a.astype(np.float32) ** 2).sum(axis=1))

    extra: dict[str, dict[str, Any]] = {}
    slices: dict[str, Any] = {"speed": [], "speed_xz": [], "mean_speed_ped": []}
    if figure:
        slices["speed"].append(speed(truth[li][:, :, levels]))
        slices["speed_xz"].append(speed(truth[li][:, :, :, row]))
        slices["mean_speed_ped"].append(truth_ped["mean_speed"])
    for label in sources:
        pred = _source_fields(run_dir, label, sample, n, window)
        finite = bool(np.isfinite(pred).all())
        err2 = ((pred - truth) ** 2).sum(axis=1)
        own = pedestrian_stats(pred, ped)
        extra[label] = {
            "rel_l2": relative_l2(pred, truth, fluid),
            "rmse_level": level_rmse(err2, fluid) / u_ref,
            "rmse_wall": binned_rmse(err2, bins, canopy, nb) / u_ref,
            "ped_mean_speed_rmse": (
                masked_rmse(own["mean_speed"], truth_ped["mean_speed"], pmask) / u_ref
                if finite
                else np.nan
            ),
            "ped_tke_rmse": (
                masked_rmse(own["tke"], truth_ped["tke"], pmask) / u_ref**2
                if finite
                else np.nan
            ),
        }
        if figure:
            slices["speed"].append(speed(pred[li][:, :, levels]))
            slices["speed_xz"].append(speed(pred[li][:, :, :, row]))
            slices["mean_speed_ped"].append(own["mean_speed"])
        del pred, err2

    # Trajectory info --------------------------------------------------------
    state_file = pathlib.Path(data._state_files[sample])
    with xr.open_dataset(state_file) as ds:
        geometry = str(
            ds.attrs.get("geometry_stl", ds.attrs.get("geometry", "?"))
        ).removesuffix(".stl")
        coords = {
            c: ds[d].values.astype(float)
            for c, d in zip(("z", "y", "x"), ("zt", "yt", "xt"))
        }
    param_file = pathlib.Path(comp.data_dir) / "param" / comp.split / state_file.name
    with xr.open_dataset(param_file) as p:
        frames = slice(start, start + n + 1)
        angle = p["inflow_angle"].values[frames]
        u_in = p["velocity_magnitude"].values[frames]
    seen = seen_in_training(comp.data_dir)
    solid = ~fluid
    built = solid.any(axis=0)
    heights = (solid.shape[0] - np.argmax(solid[::-1], axis=0)) * spacing[0]
    heights[~built] = 0.0

    # Per-sample dataset ---------------------------------------------------------
    all_sources = [*labels, PERSISTENCE, TRUTH]
    S = len(all_sources)
    curves = score["curves"]
    keys = sorted(
        {k for c in curves.values() for k in c if not k.startswith("spectrum_")}
    )
    data_vars: dict[str, Any] = {}
    for key in keys:
        table = np.full((S, n), np.nan)
        for i, s in enumerate(all_sources):
            if key in curves.get(s, {}):
                table[i] = curves[s][key]
        data_vars[key] = (("source", "lead"), table)
    nk = len(score["kh"])
    for var in ("u", "w"):
        table = np.full((S, n, nk), np.nan)
        for i, s in enumerate(all_sources):
            table[i] = curves[s][f"spectrum_{var}"]
        data_vars[f"spectrum_{var}"] = (("source", "lead", "kh"), table)
    nz = fluid.shape[0]
    for p_ in ("mean_u", "tke", "uw"):
        table = np.full((S, nz), np.nan)
        for i, s in enumerate(all_sources):
            if s in score["profiles"]:
                table[i] = score["profiles"][s][p_]
        data_vars[f"profile_{p_}"] = (("source", "z"), table)
    table_l2 = np.full((S, n), np.nan)
    table_level = np.full((S, n, nz), np.nan)
    table_wall = np.full((S, n, nb), np.nan)
    ped_speed = np.full(S, np.nan)
    ped_tke = np.full(S, np.nan)
    for i, s in enumerate(all_sources):
        if s in extra:
            table_l2[i] = extra[s]["rel_l2"]
            table_level[i] = extra[s]["rmse_level"]
            table_wall[i] = extra[s]["rmse_wall"]
            ped_speed[i] = extra[s]["ped_mean_speed_rmse"]
            ped_tke[i] = extra[s]["ped_tke_rmse"]
    data_vars |= {
        "rel_l2": (("source", "lead"), table_l2),
        "rmse_level": (("source", "lead", "z"), table_level),
        "rmse_wall": (("source", "lead", "wall_bin"), table_wall),
        "ped_mean_speed_rmse": (("source",), ped_speed),
        "ped_tke_rmse": (("source",), ped_tke),
        "wall_cells": (("wall_bin",), np.bincount(bins[canopy], minlength=nb)),
    }
    attrs: dict[str, Any] = {
        "sample": sample,
        "start": start,
        "geometry": geometry,
        "seen_in_training": int(geometry in seen),
        "ny": int(fluid.shape[1]),
        "nx": int(fluid.shape[2]),
        "nz": int(fluid.shape[0]),
        "dx": float(spacing[2]),
        "mean_building_height_m": float(heights[built].mean()) if built.any() else 0.0,
        "max_building_height_m": float(heights.max()),
        "plan_area_fraction": float(built.mean()),
        "inflow_speed_mean": float(np.mean(u_in)),
        "inflow_angle_mean": float(np.mean(angle)),
        **{f"ref_{k}": float(v) for k, v in ref.items()},
    }
    for s, stats in score["stats"].items():
        for k, v in stats.items():
            attrs[f"stat_{k}__{s}"] = float(v)
    for s, v in score["stable"].items():
        attrs[f"stable__{s}"] = int(v)
    times = score["times"]
    ds = xr.Dataset(
        data_vars,
        coords={
            "source": all_sources,
            "lead": np.arange(1, n + 1),
            "lead_time": ("lead", times[1 : n + 1]),
            "kh": score["kh"],
            "z": coords["z"],
            "wall_lo": ("wall_bin", edges[:-1]),
            "wall_hi": ("wall_bin", edges[1:]),
        },
        attrs=attrs,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(out)

    if figure:
        names = [TRUTH, *sources]
        sl = xr.Dataset(
            {
                "speed": (
                    ("source", "lead", "level", "y", "x"),
                    np.stack(slices["speed"]),
                ),
                "speed_xz": (
                    ("source", "lead", "height", "x"),
                    np.stack(slices["speed_xz"]),
                ),
                "mean_speed_ped": (
                    ("source", "y", "x"),
                    np.stack(slices["mean_speed_ped"]).astype(np.float32),
                ),
                "fluid": (("level", "y", "x"), fluid[levels]),
                "fluid_xz": (("height", "x"), fluid[:, row]),
            },
            coords={
                "source": names,
                "lead": slice_leads,
                "lead_time": ("lead", times[slice_leads]),
                "level": levels,
                "z": ("level", coords["z"][levels]),
                "height": coords["z"],
                "y": coords["y"],
                "x": coords["x"],
            },
            attrs={
                "sample": sample,
                "geometry": geometry,
                "seen_in_training": int(geometry in seen),
                "inflow_angle_deg": float(angle[0]),
                "u_ref": u_ref,
                "y_vertical_m": float(coords["y"][row]),
                "y_vertical_index": row,
                "dx": float(spacing[2]),
            },
        )
        slice_out.parent.mkdir(parents=True, exist_ok=True)
        sl.to_netcdf(slice_out)
    print(f"scored {name} sample {sample}", flush=True)
    return str(out)


def run_score(cfg: DictConfig, name: str) -> None:
    """Per-trajectory scoring (cached), then compute_metrics.py's pooled
    metrics.yaml / metrics.nc from the cached scores."""
    import pickle

    import compute_metrics
    from eval_common import comparison_config as load_comparison

    run_dir = run_dir_of(cfg, name)
    write_run_config(cfg, name)
    samples = list(range(num_samples(cfg, name)))
    cfg_dict = OmegaConf.to_container(cfg, resolve=True)
    jobs = [(cfg_dict, name, s) for s in samples]
    workers = max(1, min(int(cfg.rollout.workers), len(jobs)))
    with mp.get_context("forkserver").Pool(workers) as pool:
        for path in pool.imap_unordered(score_sample, jobs):
            print(f"  {path}", flush=True)
    cache = pathlib.Path(cfg.rollout.bulk_dir) / name / "scores"
    scores = []
    for s in samples:
        with open(cache / f"sample_{s:04d}.pkl", "rb") as f:
            scores.append(pickle.load(f))
    comp = load_comparison(run_dir)
    models = yaml.safe_load((run_dir / "models.yaml").read_text())
    labels = list(models)
    n = int(cfg.rollout.max_steps)
    pdf_leads = sorted(
        {lead if lead > 0 else n + 1 + lead for lead in comp.metrics.snapshot_leads}
        & set(range(1, n + 1))
    )
    metrics = compute_metrics._scalars(scores, samples, labels, models, comp)
    (run_dir / "metrics.yaml").write_text(yaml.safe_dump(metrics, sort_keys=False))
    compute_metrics._dataset(scores, labels, pdf_leads).to_netcdf(
        run_dir / "metrics.nc"
    )
    shutil.copyfile(
        REPO / "scripts" / "surrogate_comparison" / "metrics_reference.pdf",
        run_dir / "metrics_reference.pdf",
    )


# ---------------------------------------------------------------------------
# Stage skill: references and scores about the full-trajectory mean
# ---------------------------------------------------------------------------

TIMEMEAN = "timemean"


def anomaly_sums(
    pred: np.ndarray, truth: np.ndarray, mean: np.ndarray, mask: np.ndarray
) -> np.ndarray:
    """(T, 4) per-lead sums over the cells of `mask` and the 3 components of
    (T, 3, z, y, x) fields: squared error, (p - m)(t - m), (p - m)^2, (t - m)^2,
    with `mean` (3, z, y, x) the reference of the anomalies."""
    out = np.empty((len(pred), 4))
    m = mean[:, mask]
    for n in range(len(pred)):
        p = pred[n][:, mask].astype(np.float64)
        t = truth[n][:, mask].astype(np.float64)
        pa, ta = p - m, t - m
        out[n] = [((p - t) ** 2).sum(), (pa * ta).sum(), (pa**2).sum(), (ta**2).sum()]
    return out


def acc_from_sums(sums: np.ndarray) -> np.ndarray:
    """(T,) anomaly correlation from anomaly_sums (NaN without anomalies)."""
    with np.errstate(all="ignore"):
        return sums[:, 1] / np.sqrt(sums[:, 2] * sums[:, 3])


def trajectory_mean(data: Any, sample: int, chunk: int = 60) -> np.ndarray:
    """(3, z, y, x) time mean of u, v, w over every stored frame."""
    from eval_common import load_states

    velocity = [list(data.state_vars).index(v) for v in VELOCITY]
    length = int(data._traj_lengths[sample])
    total = None
    for a in range(0, length, chunk):
        part = load_states(data, sample, range(a, min(a + chunk, length)))[:, velocity]
        s = part.sum(axis=0, dtype=np.float64)
        total = s if total is None else total + s
    assert total is not None
    return (total / length).astype(np.float32)


def skill_sample(args: tuple[dict, str, int]) -> str:
    """skill/sample_<NNNN>.nc: per lead and source (models, persistence and
    the full-trajectory uDALES mean `timemean`), nRMSE in % of the
    trajectory-mean inflow speed U_in, over all fluid cells and at the
    pedestrian level, and the ACC about the full-trajectory mean; the
    uDALES-halves floors of the pedestrian time-mean speed and the window
    profiles."""
    cfg_dict, name, sample = args
    import compute_metrics
    from eval_common import comparison_config as load_comparison
    from eval_common import load_states, open_dataset
    from neural_surrogate_baselines import diagnostics

    cfg = OmegaConf.create(cfg_dict)
    run_dir = run_dir_of(cfg, name)
    out = run_dir / "skill" / f"sample_{sample:04d}.nc"
    if out.exists():
        return str(out)
    comp = load_comparison(run_dir)
    models = yaml.safe_load((run_dir / "models.yaml").read_text())
    labels = list(models)
    train_cfg = OmegaConf.load(
        pathlib.Path(models[labels[0]]["model_dir"]) / "config.yaml"
    )
    data = open_dataset(train_cfg, comp.data_dir, comp.split, sdf_features="none")
    n = int(cfg.rollout.max_steps)
    with xr.open_dataset(
        compute_metrics._rollout_file(run_dir, labels[0], sample)
    ) as ds:
        start = int(ds.attrs["start"])
    velocity = [list(data.state_vars).index(v) for v in VELOCITY]
    window = load_states(data, sample, range(start, start + n + 1))[:, velocity]
    truth = window[1:]
    fluid = data.geometry_for(sample).numpy().astype(bool)
    ped = int(comp.metrics.pedestrian_level)
    pmask = np.zeros_like(fluid)
    pmask[ped] = fluid[ped]
    mean = trajectory_mean(data, sample)
    state_file = pathlib.Path(data._state_files[sample])
    param_file = pathlib.Path(comp.data_dir) / "param" / comp.split / state_file.name
    with xr.open_dataset(param_file) as prm:
        u_in = float(prm["velocity_magnitude"].values.mean())
    sources = [*labels, PERSISTENCE, TIMEMEAN]
    sums = np.full((len(sources), n, 4), np.nan)
    sums_ped = np.full((len(sources), n, 4), np.nan)
    for i, label in enumerate(sources):
        if label == TIMEMEAN:
            pred = np.broadcast_to(mean, truth.shape)
        else:
            pred = _source_fields(run_dir, label, sample, n, window)
        sums[i] = anomaly_sums(pred, truth, mean, fluid)
        sums_ped[i] = anomaly_sums(pred, truth, mean, pmask)
        del pred
    cells, cells_ped = 3 * fluid.sum(), 3 * pmask.sum()
    # Floors: the first against the second half of the uDALES window.
    half = n // 2
    first, second = truth[:half], truth[half:]
    sp1 = pedestrian_stats(first, ped)["mean_speed"]
    sp2 = pedestrian_stats(second, ped)["mean_speed"]
    floor_ped_speed = masked_rmse(sp1, sp2, fluid[ped])
    prof = {
        h: diagnostics.profiles(f, fluid)
        for h, f in (("first", first), ("second", second))
    }
    ds = xr.Dataset(
        {
            "nrmse": (("source", "lead"), 100 * np.sqrt(sums[:, :, 0] / cells) / u_in),
            "nrmse_ped": (
                ("source", "lead"),
                100 * np.sqrt(sums_ped[:, :, 0] / cells_ped) / u_in,
            ),
            "acc_full": (
                ("source", "lead"),
                np.stack([acc_from_sums(s) for s in sums]),
            ),
            "acc_ped_full": (
                ("source", "lead"),
                np.stack([acc_from_sums(s) for s in sums_ped]),
            ),
            **{
                f"profile_{k}_{h}": (("z",), prof[h][k])
                for h in prof
                for k in ("mean_u", "tke", "uw")
            },
        },
        coords={"source": sources, "lead": np.arange(1, n + 1)},
        attrs={
            "sample": sample,
            "u_in": u_in,
            "floor_ped_speed_ms": floor_ped_speed,
            "trajectory_frames": int(data._traj_lengths[sample]),
        },
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(out)
    print(f"skill {name} sample {sample}", flush=True)
    return str(out)


def run_skill(cfg: DictConfig, name: str) -> None:
    samples = list(range(num_samples(cfg, name)))
    cfg_dict = OmegaConf.to_container(cfg, resolve=True)
    jobs = [(cfg_dict, name, s) for s in samples]
    workers = max(1, min(int(cfg.rollout.workers), len(jobs)))
    with mp.get_context("forkserver").Pool(workers) as pool:
        for path in pool.imap_unordered(skill_sample, jobs):
            print(f"  {path}", flush=True)


def training_facts(model_dir: str) -> dict[str, Any]:
    """What a model folder records about its training: logged epochs and
    wall-clock hours (metrics.csv, the last training stage only), the
    rollout horizon of the loss and the steps it backpropagates through,
    the checkpoint rule, precision, task, LoRA rank and the folder it was
    initialised from."""
    import csv

    d = pathlib.Path(model_dir)
    c = OmegaConf.load(d / "config.yaml")
    with open(d / "metrics.csv") as f:
        rows = list(csv.DictReader(f))
    sel = lambda key: OmegaConf.select(c, key, default=None)  # noqa: E731
    horizon = sel("dataset.pushforward_steps")
    unroll = None
    for key in ("trainer.grad_unroll_steps", "training.grad_unroll_steps"):
        unroll = unroll or sel(key)
    amp, amp_dtype = None, None
    for root in ("trainer", "training"):
        amp = amp if amp is not None else sel(f"{root}.amp")
        amp_dtype = amp_dtype or sel(f"{root}.amp_dtype")
    lora = sel("lora.rank") if sel("method") == "lora" else None
    pre = sel("pretrained_dir")
    return {
        "epochs_logged": len(rows),
        "hours_logged": sum(float(r.get("seconds") or 0) for r in rows) / 3600,
        "loss_horizon": None if horizon is None else int(horizon),
        "grad_unroll_steps": None if unroll is None else int(unroll),
        "best_val_epoch": int(min(rows, key=lambda r: float(r["val_loss"]))["epoch"]),
        "patience": (
            sel("trainer.patience")
            if sel("trainer.patience") is not None
            else sel("training.patience")
        ),
        "precision": f"{amp_dtype} mixed" if amp else "fp32",
        "task": str(sel("task")),
        "lora_rank": lora,
        "initialised_from": None if pre is None else pathlib.Path(str(pre)).name,
        "batch_size": sel("batch_sampler.batch_size"),
        "lr": sel("optimizer.lr"),
    }


def write_training(cfg: DictConfig) -> None:
    """{results_dir}/rollout/training.json: training_facts of every model."""
    import json

    dirs = list(
        dict.fromkeys(str(e.dir) for s in cfg.rollout.setups.values() for e in s.models)
    )
    facts = {pathlib.Path(d).name: training_facts(d) for d in dirs}
    out = pathlib.Path(cfg.results_dir) / "rollout" / "training.json"
    out.write_text(json.dumps(facts, indent=1))


def run(cfg: DictConfig) -> None:
    stages = list(cfg.rollout.stages)
    for name in cfg.rollout.setups:
        print(f"== {name}: {run_dir_of(cfg, name)}", flush=True)
        if "rollouts" in stages:
            run_rollouts(cfg, name)
        if "score" in stages:
            run_score(cfg, name)
        if "skill" in stages:
            run_skill(cfg, name)
    if "skill" in stages:
        write_training(cfg)
    print(f"Saved the rollout results in {pathlib.Path(cfg.results_dir) / 'rollout'}")


@hydra.main(  # type: ignore[misc, unused-ignore]
    version_base=None, config_path="configs", config_name="scales"
)
def main(cfg: DictConfig) -> None:
    run(cfg)


if __name__ == "__main__":
    main()
