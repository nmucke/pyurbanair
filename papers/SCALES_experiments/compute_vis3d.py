"""Full 3D velocity fields for the 3D figures of the SCALES paper (plot_vis3d.py).

Config: configs/scales.yaml, block `vis3d` (and `split`, `seed`, `device`).

    # stage rollout (CPU) reads the stored rollouts of compute_rollout.py;
    # stage generator (GPU) takes the campaign's GPU flock itself (do not wrap
    # the command in flock(1))
    JAX_PLATFORMS=cpu pixi run -e cuda --as-is python papers/SCALES_experiments/compute_vis3d.py

Stages (`vis3d.stages`):

  rollout    per case of `vis3d.rollout.cases` (setup of `rollout.setups`,
             trajectory index), at the lead steps `vis3d.rollout.leads` (5 s
             each, after compute_rollout.py's start frame, attr `start`): the
             uDALES frame and the predictions of the models
             `vis3d.rollout.models[setup]` (rollout labels = model folder
             names), read from compute_rollout.py's stored rollouts
             (`{results_dir}/rollout/<setup>/rollouts/<label>/sample_NNNN.nc`),
             so they are the very rollouts of the paper's tables (y-periodic,
             the truth run's inlet turbulence in replace mode, ramp 4). Run
             compute_rollout.py's `rollouts` stage first.
  generator  one uDALES snapshot (`vis3d.generator.trajectory`, frame
             `time_index`) and `draws` spin-up generator draws
             (`vis3d.generator.model_dir`, its trained sampler and step count:
             Euler, 50 steps; frozen size-B decoder) with that snapshot's
             inflow history and geometry; draw k uses the noise seed
             5000 (seed + 1) + k, the seed of draw k of compute_fm.py's figure
             snapshot, so draw 0 is the first draw of the paper's generator
             field figure (checked against results/fm/slices when present,
             attr `matches_fm_slices`).
  autoencoder per case of `vis3d.autoencoder.cases` (setup of
             `autoencoder_fields.setups`, trajectory index): the snapshot
             `time_index` of that setup (the snapshot of the AE field
             figure) and its reconstruction by the autoencoder
             `autoencoder_fields.models[main_model]` (trained spatial mode,
             posterior-mean latent), the whole domain as compute_ae_fields.py
             reconstructs it; the GPU part runs under the campaign's flock.

Outputs, `{results_dir}/vis3d/`:
  rollout_<setup>_traj_XX.nc   u, v, w (source, lead, z, y, x; m/s; source =
                               truth + the model labels), fluid (z, y, x;
                               1 = fluid cell), coords z, y, x (cell centres,
                               m), lead, lead_time (s after the start frame),
                               inflow_speed / inflow_angle_deg (lead; m/s,
                               deg from +x) of the shown frames;
                               attrs geometry, start, inflow speed / angle at
                               the start frame, u_in (trajectory mean inflow
                               speed), seen_in_training, rollout settings
  generator_<setup>_traj_XX.nc u, v, w (source: truth, draw_0.., z, y, x),
                               fluid and coords as above; attrs time_index,
                               time_s, inflow speed / angle, seeds, sampler
  ae_<setup>_traj_XX.nc        u, v, w (source: truth, recon, z, y, x), fluid
                               and coords as above; attrs geometry,
                               time_index, time_s, inflow speed / angle,
                               u_in, model_dir, spatial_mode, rmse_m_s

Velocities are stored with zlib and `least_significant_digit` 3 (1 mm/s),
far below what a rendering resolves. Existing files are skipped (resumable).
"""

from __future__ import annotations

import pathlib
import sys
from typing import Any

import hydra
import numpy as np
import xarray as xr
from omegaconf import DictConfig, OmegaConf

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "utils"))
sys.path.insert(0, str(REPO / "scripts" / "surrogate_comparison"))

VELOCITY = ("u", "v", "w")


def _encoding(names: list[str]) -> dict[str, dict[str, Any]]:
    enc: dict[str, dict[str, Any]] = {
        v: {
            "zlib": True,
            "complevel": 4,
            "least_significant_digit": 3,
            "dtype": "float32",
        }
        for v in VELOCITY
    }
    enc["fluid"] = {"zlib": True, "dtype": "int8"}
    return {k: v for k, v in enc.items() if k in names}


def _write(ds: xr.Dataset, path: pathlib.Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.nc")
    ds.to_netcdf(tmp, encoding=_encoding(list(ds.data_vars)))
    tmp.replace(path)


def _grid(state_file: pathlib.Path) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    with xr.open_dataset(state_file) as ds:
        coords = {
            c: ds[d].values.astype(float)
            for c, d in zip(("z", "y", "x"), ("zt", "yt", "xt"))
        }
        geometry = str(
            ds.attrs.get("geometry_stl", ds.attrs.get("geometry", "?"))
        ).removesuffix(".stl")
        times = ds["time"].values.astype(float)
    return coords, {"geometry": geometry, "times": times}


def rollout_case(cfg: DictConfig, setup: str, sample: int, out: pathlib.Path) -> None:
    """rollout_<setup>_traj_XX.nc: uDALES and the stored rollouts at the leads."""
    from compute_ae import seen_in_training
    from eval_common import load_states, open_dataset

    vc = cfg.vis3d.rollout
    data_dir = str(cfg.rollout.setups[setup].data_dir)
    labels = [str(m) for m in vc.models[setup]]
    leads = [int(lead) for lead in vc.leads]
    run_dir = REPO / cfg.results_dir / "rollout" / setup / "rollouts"
    train_cfg = OmegaConf.load(REPO / "model_weights" / labels[0] / "config.yaml")
    data = open_dataset(train_cfg, str(REPO / data_dir), cfg.split, sdf_features="none")
    velocity = [list(data.state_vars).index(v) for v in VELOCITY]
    fields, attrs = [], {}
    for label in labels:
        with xr.open_dataset(run_dir / label / f"sample_{sample:04d}.nc") as ds:
            start = int(ds.attrs["start"])
            attrs[label] = {
                k: ds.attrs[k] for k in ds.attrs if k.startswith(("inlet_", "periodic"))
            }
            lead_coord = ds["lead"].values.astype(int)
            idx = [int(np.flatnonzero(lead_coord == lead)[0]) for lead in leads]
            sel = ds.isel(time=idx)
            fields.append(np.stack([sel[v].values for v in VELOCITY], axis=1))
            rollout_times = sel["time"].values.astype(float)
    truth = load_states(data, sample, [start + lead for lead in leads])[:, velocity]
    state_file = pathlib.Path(data._state_files[sample])
    coords, info = _grid(state_file)
    assert np.allclose(
        info["times"][[start + lead for lead in leads]], rollout_times, atol=0.05
    )
    fluid = data.geometry_for(sample).numpy().astype(bool)
    stack = np.stack([truth, *fields]).astype(np.float32)  # (source, lead, 3, z, y, x)
    param_file = REPO / data_dir / "param" / cfg.split / state_file.name
    with xr.open_dataset(param_file) as p:
        u_in = float(p["velocity_magnitude"].values.mean())
        speed0 = float(p["velocity_magnitude"].values[start])
        angle0 = float(p["inflow_angle"].values[start])
        frames = [start + lead for lead in leads]
        speed_l = p["velocity_magnitude"].values[frames].astype(float)
        angle_l = p["inflow_angle"].values[frames].astype(float)
    dims = ("source", "lead", "z", "y", "x")
    ds = xr.Dataset(
        {
            **{v: (dims, stack[:, :, c]) for c, v in enumerate(VELOCITY)},
            "fluid": (("z", "y", "x"), fluid.astype(np.int8)),
        },
        coords={
            "source": ["truth", *labels],
            "lead": leads,
            "lead_time": ("lead", info["times"][frames] - info["times"][start]),
            "inflow_speed": ("lead", speed_l),
            "inflow_angle_deg": ("lead", angle_l),
            **coords,
        },
        attrs={
            "setup": setup,
            "sample": sample,
            "geometry": info["geometry"],
            "seen_in_training": int(
                info["geometry"] in seen_in_training(REPO / data_dir)
            ),
            "start": start,
            "inflow_speed_start": speed0,
            "inflow_angle_deg_start": angle0,
            "u_in": u_in,
            **{
                f"{k}__{label}": str(v)
                for label, a in attrs.items()
                for k, v in a.items()
            },
        },
    )
    _write(ds, out)
    print(f"wrote {out}", flush=True)


def generator_case(cfg: DictConfig, out: pathlib.Path) -> None:
    """generator_<setup>_traj_XX.nc: one uDALES snapshot and generator draws."""
    import torch
    from compute_ae import gpu_lock
    from eval_common import (
        device,
        generator_samples,
        load_latent_generator,
        load_states,
        open_dataset,
    )

    gc = cfg.vis3d.generator
    traj, t_fig = int(gc.trajectory), int(gc.time_index)
    torch.set_num_threads(8)
    from compute_ae import set_decode_mode

    model, train_cfg = load_latent_generator(REPO / gc.model_dir, torch.device("cpu"))
    set_decode_mode(model, cfg.generator.get("decode_spatial_mode"))  # as compute_fm.py
    data = open_dataset(train_cfg, str(REPO / gc.data_dir), cfg.split)
    velocity = [list(data.state_vars).index(v) for v in VELOCITY]
    steps = int(train_cfg.generator.sampling.num_steps)
    sampler = str(
        OmegaConf.select(train_cfg, "generator.sampling.sampler", default="euler")
    )
    truth = load_states(data, traj, [t_fig])[0]
    hist = data.params_hist_for(traj, t_fig)[None]
    seeds = [5000 * (int(cfg.seed) + 1) + k for k in range(int(gc.draws))]
    dev = device(cfg.device)
    lock = None if cfg.vis3d.gpu_lock is None else str(REPO / cfg.vis3d.gpu_lock)
    with gpu_lock(lock):
        model.to(dev)
        try:
            draws = np.concatenate(
                [
                    generator_samples(
                        model, hist, data, traj, s, steps, 1, dev, sampler=sampler
                    )
                    for s in seeds
                ]
            )
        finally:
            model.to("cpu")
            torch.cuda.empty_cache()
    state_file = pathlib.Path(data._state_files[traj])
    coords, info = _grid(state_file)
    fluid = data.geometry_for(traj).numpy().astype(bool)
    stack = np.concatenate([truth[None], draws])[:, velocity].astype(np.float32)
    # Draw 0 against the stored planes of compute_fm.py's figure snapshot.
    match = -1.0
    fm = REPO / cfg.results_dir / "fm" / "slices" / f"{gc.setup}_traj_{traj:02d}.nc"
    if fm.exists():
        with xr.open_dataset(fm) as s:
            if int(s.attrs["time_index"]) == t_fig:
                lv = [
                    int(np.argmin(np.abs(coords["z"] - h))) for h in s["height"].values
                ]
                ref = s["gen_h"].isel(draw=0).values  # (component, height, y, x)
                mine = stack[1][:, lv]
                match = float(np.abs(mine - ref).max())
    ds = xr.Dataset(
        {
            **{
                v: (("source", "z", "y", "x"), stack[:, c])
                for c, v in enumerate(VELOCITY)
            },
            "fluid": (("z", "y", "x"), fluid.astype(np.int8)),
        },
        coords={
            "source": ["truth", *[f"draw_{k}" for k in range(len(seeds))]],
            **coords,
        },
        attrs={
            "setup": str(gc.setup),
            "sample": traj,
            "geometry": info["geometry"],
            "time_index": t_fig,
            "time_s": float(info["times"][t_fig]),
            "inflow_angle_deg": float(hist[0, -1, 0]),
            "inflow_speed": float(hist[0, -1, 1]),
            "seeds": seeds,
            "sampler": sampler,
            "num_steps": steps,
            "model_dir": str(gc.model_dir),
            "max_abs_diff_vs_fm_slices": match,
        },
    )
    _write(ds, out)
    print(
        f"wrote {out} (max |draw 0 - fm slices| = {match:.2e} m/s; -1: not checked)",
        flush=True,
    )


def autoencoder_case(cfg: DictConfig, setup: str, traj: int, out: pathlib.Path) -> None:
    """ae_<setup>_traj_XX.nc: one uDALES snapshot and its AE reconstruction."""
    import torch
    from compute_ae import gpu_lock
    from compute_ae_fields import _reconstruct
    from eval_common import device, load_model, load_states, open_dataset

    af = cfg.autoencoder_fields
    model_dir = str(af.models[str(af.main_model)])
    scfg = af.setups[setup]
    from compute_ae import set_decode_mode

    model, train_cfg = load_model(REPO / model_dir, torch.device("cpu"))
    model.ae.latent_type = "mode"  # posterior mean
    set_decode_mode(model, af.get("decode_spatial_mode"))  # as compute_ae_fields.py
    data = open_dataset(
        train_cfg, str(REPO / scfg.data_dir), cfg.split, random_crop_size=None
    )
    t_idx = min(int(scfg.time_index), data._traj_lengths[traj] - 1)
    state = load_states(data, traj, [t_idx])[0]
    dev = device(cfg.device)
    lock = None if cfg.vis3d.gpu_lock is None else str(REPO / cfg.vis3d.gpu_lock)
    with gpu_lock(lock):
        model.to(dev)
        try:
            recon = _reconstruct(model, data, traj, state, dev)
        finally:
            model.to("cpu")
            torch.cuda.empty_cache()
    velocity = [list(data.state_vars).index(v) for v in VELOCITY]
    state_file = pathlib.Path(data._state_files[traj])
    coords, info = _grid(state_file)
    fluid = data.geometry_for(traj).numpy().astype(bool)
    stack = np.stack([state, recon])[:, velocity].astype(np.float32)
    rmse = float(np.sqrt(((stack[1] - stack[0])[:, fluid] ** 2).mean()))
    with xr.open_dataset(
        REPO / scfg.data_dir / "param" / cfg.split / state_file.name
    ) as p:
        u_in = float(p["velocity_magnitude"].values.mean())
        angle = float(p["inflow_angle"].values[t_idx])
        speed = float(p["velocity_magnitude"].values[t_idx])
    ds = xr.Dataset(
        {
            **{
                v: (("source", "z", "y", "x"), stack[:, c])
                for c, v in enumerate(VELOCITY)
            },
            "fluid": (("z", "y", "x"), fluid.astype(np.int8)),
        },
        coords={"source": ["truth", "recon"], **coords},
        attrs={
            "setup": setup,
            "sample": traj,
            "geometry": info["geometry"],
            "time_index": t_idx,
            "time_s": float(info["times"][t_idx]),
            "inflow_angle_deg": angle,
            "inflow_speed": speed,
            "u_in": u_in,
            "model_dir": model_dir,
            "spatial_mode": str(model.spatial_mode),
            "latent_type": "mode",
            "rmse_m_s": rmse,
        },
    )
    _write(ds, out)
    print(f"wrote {out} (rmse {rmse:.3f} m/s)", flush=True)


def run(cfg: DictConfig) -> None:
    vc = cfg.vis3d
    out = REPO / cfg.results_dir / "vis3d"
    if "rollout" in vc.stages:
        for case in vc.rollout.cases:
            setup, sample = str(case[0]), int(case[1])
            path = out / f"rollout_{setup}_traj_{sample:02d}.nc"
            if not path.exists():
                rollout_case(cfg, setup, sample, path)
    if "generator" in vc.stages:
        gc = vc.generator
        path = out / f"generator_{gc.setup}_traj_{int(gc.trajectory):02d}.nc"
        if not path.exists():
            generator_case(cfg, path)
    if "autoencoder" in vc.stages:
        for case in vc.autoencoder.cases:
            setup, traj = str(case[0]), int(case[1])
            path = out / f"ae_{setup}_traj_{traj:02d}.nc"
            if not path.exists():
                autoencoder_case(cfg, setup, traj, path)
    print(f"Saved the 3D fields in {out}")


@hydra.main(  # type: ignore[misc, unused-ignore]
    version_base=None, config_path="configs", config_name="scales"
)
def main(cfg: DictConfig) -> None:
    run(cfg)


if __name__ == "__main__":
    main()
