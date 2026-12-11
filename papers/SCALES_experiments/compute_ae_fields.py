"""Autoencoder reconstructions on planes, for the qualitative SCALES figures.

Config: configs/scales.yaml, block `autoencoder_fields`.

    pixi run -e cuda python papers/SCALES_experiments/compute_ae_fields.py
    pixi run -e cuda python papers/SCALES_experiments/compute_ae_fields.py \
        autoencoder_fields.setups.barcelona.time_index=100

For every setup (UrbanTALES test split, Barcelona zero-shot) and every listed
trajectory, one snapshot (`time_index`) is reconstructed whole by the main
autoencoder (its trained spatial mode, or `decode_spatial_mode`; posterior-mean latent); the
`compare_trajectories` are also reconstructed by every other model of
`models` (the size-S variant). Only planes are stored:

  horizontal  the levels nearest to `heights_m` (cell centres)
  x-z         through the tallest building and through the y row of the
              central half with the most building cells
  y-z         through the tallest building

Outputs, `{results_dir}/ae_fields/<setup>/traj_XX_<model>.nc` (one per
trajectory and model; existing files are kept, so a crashed run resumes):
truth_h / recon_h (height, component, y, x), truth_xz / recon_xz (xz_plane,
component, z, x), truth_yz / recon_yz (component, z, y), the fluid masks of
each, the coordinates, and in attrs the geometry name, snapshot time, inflow
speed and angle (deg from +x) of that snapshot, the tallest building, the
encoder tile shape and the grid spacing.
"""

from __future__ import annotations

import pathlib
import sys
from typing import Any

import hydra
import numpy as np
import xarray as xr
from omegaconf import DictConfig

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "utils"))

COMPONENTS = ("u", "v", "w")


# ---------------------------------------------------------------------------
# Plane selection (pure numpy, tested without the model)
# ---------------------------------------------------------------------------


def nearest_levels(z: np.ndarray, heights: list[float]) -> list[int]:
    return [int(np.argmin(np.abs(z - h))) for h in heights]


def building_height_map(fluid: np.ndarray, dz: float) -> np.ndarray:
    """(y, x) building height (m): solid cells per column times dz."""
    return (~fluid.astype(bool)).sum(axis=0) * dz


def tallest_building(fluid: np.ndarray, dz: float) -> tuple[int, int, float]:
    """(y, x) index and height of the tallest column; among equally tall
    columns the one nearest the centroid of that top-height footprint."""
    h = building_height_map(fluid, dz)
    ys, xs = np.nonzero(h == h.max())
    i = int(np.argmin((ys - ys.mean()) ** 2 + (xs - xs.mean()) ** 2))
    return int(ys[i]), int(xs[i]), float(h.max())


def densest_row(fluid: np.ndarray) -> int:
    """y index of the row of the central half with the most building cells."""
    ny = fluid.shape[1]
    lo, hi = ny // 4, 3 * ny // 4
    solid = (~fluid.astype(bool)).sum(axis=(0, 2))
    return lo + int(np.argmax(solid[lo:hi]))


def planes(
    truth: np.ndarray,
    recon: np.ndarray,
    fluid: np.ndarray,
    levels: list[int],
    xz_rows: list[int],
    yz_col: int,
) -> dict[str, np.ndarray]:
    """Slices of (3, z, y, x) truth and reconstruction and the (z, y, x) mask."""
    out = {}
    for name, f in (("truth", truth), ("recon", recon)):
        f = f.astype(np.float32)
        out[f"{name}_h"] = f[:, levels].swapaxes(0, 1)  # (height, comp, y, x)
        out[f"{name}_xz"] = f[:, :, xz_rows].transpose(2, 0, 1, 3)  # (p, c, z, x)
        out[f"{name}_yz"] = f[:, :, :, yz_col]  # (comp, z, y)
    out["fluid_h"] = fluid[levels].astype(np.int8)
    out["fluid_xz"] = fluid[:, xz_rows].swapaxes(0, 1).astype(np.int8)
    out["fluid_yz"] = fluid[:, :, yz_col].astype(np.int8)
    return out


def write_planes(
    path: pathlib.Path,
    sl: dict[str, np.ndarray],
    z: np.ndarray,
    y: np.ndarray,
    x: np.ndarray,
    levels: list[int],
    attrs: dict,
) -> None:
    dims = {
        "truth_h": ("height", "component", "y", "x"),
        "recon_h": ("height", "component", "y", "x"),
        "fluid_h": ("height", "y", "x"),
        "truth_xz": ("xz_plane", "component", "z", "x"),
        "recon_xz": ("xz_plane", "component", "z", "x"),
        "fluid_xz": ("xz_plane", "z", "x"),
        "truth_yz": ("component", "z", "y"),
        "recon_yz": ("component", "z", "y"),
        "fluid_yz": ("z", "y"),
    }
    ds = xr.Dataset(
        {k: (d, sl[k]) for k, d in dims.items()},
        coords={
            "height": [float(z[i]) for i in levels],
            "component": list(COMPONENTS),
            "z": z,
            "y": y,
            "x": x,
        },
        attrs=attrs,
    )
    enc = {"zlib": True, "complevel": 4}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.nc")
    ds.to_netcdf(tmp, encoding={k: enc for k in ds.data_vars})
    tmp.replace(path)


# ---------------------------------------------------------------------------
# Model evaluation
# ---------------------------------------------------------------------------


def _reconstruct(model: Any, data: Any, traj: int, state: np.ndarray, dev: Any) -> Any:
    """One (3, z, y, x) snapshot through the autoencoder."""
    import torch
    from eval_common import expand

    with torch.no_grad():
        x = torch.from_numpy(state[None]).to(dev)
        geom = expand(data.geometry_for(traj), 1, dev)
        feat = expand(data.geom_features_for(traj), 1, dev)
        out = model(x, geom, feat).float().cpu().numpy()[0]
        del x
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out


def _geometry_name(data_dir: pathlib.Path, state_file: pathlib.Path) -> str:
    """UrbanTALES STL stem (from the state file's attrs) or the case name."""
    with xr.open_dataset(state_file) as ds:
        if "geometry_stl" in ds.attrs:
            return str(ds.attrs["geometry_stl"]).removesuffix(".stl")
        return str(ds.attrs.get("geometry", data_dir.name))


def run(cfg: DictConfig) -> None:
    from compute_ae import set_decode_mode
    from eval_common import device, grid_spacing, load_model, open_dataset, read_states

    ev = cfg.autoencoder_fields
    dev = device(cfg.device)
    out_root = pathlib.Path(cfg.results_dir) / "ae_fields"
    heights = [float(h) for h in ev.heights_m]
    main = str(ev.main_model)
    order = [main] + [m for m in ev.models if m != main]
    for name in order:
        model = None
        for setup, scfg in ev.setups.items():
            data_dir = pathlib.Path(scfg.data_dir)
            trajs = scfg.trajectories
            if name != main:
                trajs = scfg.compare_trajectories
            todo_dir = out_root / str(setup)
            # Trajectory list resolved after opening the dataset (null = all).
            if trajs is not None and all(
                (todo_dir / f"traj_{int(t):02d}_{name}.nc").exists() for t in trajs
            ):
                print(f"{name} {setup}: all cached")
                continue
            if model is None:
                model, train_cfg = load_model(ev.models[name], dev)
                model.ae.latent_type = "mode"  # posterior mean
                set_decode_mode(model, ev.get("decode_spatial_mode"))
                print(f"loaded {name}: {ev.models[name]} ({model.spatial_mode} mode)")
            data = open_dataset(
                train_cfg, str(data_dir), cfg.split, random_crop_size=None
            )
            n_traj = len(data._state_files)
            trajs = list(range(n_traj)) if trajs is None else [int(t) for t in trajs]
            for traj in trajs:
                path = todo_dir / f"traj_{traj:02d}_{name}.nc"
                if path.exists():
                    continue
                state_file = data._state_files[traj]
                t_idx = min(int(scfg.time_index), data._traj_lengths[traj] - 1)
                state = read_states(state_file, data.state_vars, [t_idx])[0]
                recon = _reconstruct(model, data, traj, state, dev)
                fluid = data.geometry_for(traj).numpy().astype(bool)
                dz, dy, dx = grid_spacing(data, traj)
                with xr.open_dataset(state_file) as ds:
                    z = ds["zt"].values.astype(float)
                    y = ds["yt"].values.astype(float)
                    x = ds["xt"].values.astype(float)
                    time_s = float(ds["time"].values[t_idx])
                param_file = data_dir / "param" / cfg.split / state_file.name
                with xr.open_dataset(param_file) as p:
                    angle = float(p["inflow_angle"].values[t_idx])
                    speed = float(p["velocity_magnitude"].values[t_idx])
                levels = nearest_levels(z, heights)
                ty, tx, th = tallest_building(fluid, dz)
                rows = [ty, densest_row(fluid)]
                sl = planes(state, recon, fluid, levels, rows, tx)
                attrs = {
                    "setup": str(setup),
                    "traj": traj,
                    "sample": state_file.stem,
                    "geometry": _geometry_name(data_dir, state_file),
                    "model": name,
                    "model_dir": str(ev.models[name]),
                    "spatial_mode": str(model.spatial_mode),
                    "latent_type": "mode",
                    "time_index": t_idx,
                    "time_s": time_s,
                    "inflow_angle_deg": angle,
                    "inflow_speed_ms": speed,
                    "tallest_y_index": ty,
                    "tallest_x_index": tx,
                    "tallest_height_m": th,
                    "xz_rows": rows,
                    "xz_y_m": [float(y[r]) for r in rows],
                    "yz_x_m": float(x[tx]),
                    "tile_shape": [int(s) for s in model.encoder_crop_size],
                    "dz": dz,
                    "dy": dy,
                    "dx": dx,
                }
                write_planes(path, sl, z, y, x, levels, attrs)
                err = np.sqrt(((recon - state)[:, fluid] ** 2).mean())
                print(
                    f"{name} {setup} traj {traj} {attrs['geometry']} "
                    f"t={time_s:.0f}s grid {list(fluid.shape)}: rmse {err:.3f} m/s"
                )
        del model


@hydra.main(  # type: ignore[misc, unused-ignore]
    version_base=None, config_path="configs", config_name="scales"
)
def main(cfg: DictConfig) -> None:
    run(cfg)


if __name__ == "__main__":
    main()
