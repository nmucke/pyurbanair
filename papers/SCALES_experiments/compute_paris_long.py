"""Paris: the nRMSE by height and by wall distance of the zero-shot models over
the first 50 leads, from the full fields (one streaming pass per case).

    bash .temp/paris_figs/heavy.sh pixi run -e dev --as-is python papers/SCALES_experiments/compute_paris_long.py
    # some cases only
    ... compute_paris_long.py '+paris_long.cases=[paris]'

Config: configs/scales.yaml (`rollout_extra.paris`, `autoencoder.wall_distance_edges_m`).
Reads per case (paris.py): the models' traj_00_fields.nc (paris.models; paris.Fields,
one lead at a time) and uDALES' leads 1..50 (paris.truth_fields_file when complete,
else paris.Truth).

Writes {results_dir}/rollout_figs/paris/<case>/heat.nc (skipped when present; one
case at a time, so the job is resumable), with the definitions of
compute_rollout.py's per_sample files:
  rmse_level (source, lead, z)        RMSE (m/s) over the fluid cells of each level
                                      (compute_rollout.level_rmse)
  rmse_wall (source, lead, wall_bin)  RMSE (m/s) over the fluid cells below the
                                      canopy top k_c by distance to the nearest
                                      solid cell centre (compute_ae.wall_distance,
                                      right-closed bins wall_distance_edges_m + a
                                      last bin to infinity; coords wall_lo, wall_hi)
  u_state (lead)                      the inflow speed of the uDALES state (m/s),
                                      to normalise per state
  attrs: H, z_c, k_c, U_in (truth/reference_00.json)
"""

from __future__ import annotations

import time

import hydra
import numpy as np
import paris
import xarray as xr
from compute_ae import distance_bins, wall_distance
from compute_rollout import binned_rmse, level_rmse
from omegaconf import DictConfig


def run_case(cfg: DictConfig, case: str) -> None:
    out = paris.cache_dir(cfg, case) / "heat.nc"
    if out.exists():
        return
    ref = paris.reference(cfg, case)
    fluid = paris.fluid(cfg, case)
    z, y, x = paris.grid(cfg, case)
    edges = np.array([*cfg.autoencoder.wall_distance_edges_m, np.inf], float)
    nb = len(edges) - 1
    bins = distance_bins(
        wall_distance(
            fluid, (float(np.diff(z)[0]), float(np.diff(y)[0]), float(np.diff(x)[0]))
        ),
        edges,
    )
    canopy = fluid.copy()
    canopy[int(ref["k_c"]) :] = False
    models = paris.folders(cfg)
    leads = np.arange(1, paris.FIRST + 1)
    tf = paris.truth_fields_file(cfg, case)
    truth = paris.Fields(tf) if tf.exists() else paris.Truth(cfg, case)
    fields = {
        m: paris.Fields(paris.fields_file(cfg, case, f)) for m, f in models.items()
    }
    level = np.full((len(models), len(leads), len(z)), np.nan)
    wall = np.full((len(models), len(leads), nb), np.nan)
    for i, k in enumerate(leads):
        t0 = time.time()
        u = truth.lead(int(k))
        for j, m in enumerate(models):
            err2 = ((fields[m].lead(int(k)) - u) ** 2).sum(axis=0)[None]
            level[j, i] = level_rmse(err2, fluid)[0]
            wall[j, i] = binned_rmse(err2, bins, canopy, nb)[0]
        print(f"[paris_long] {case} lead {k} {time.time() - t0:.0f} s", flush=True)
    for f in [truth, *fields.values()]:
        f.close()
    ds = xr.Dataset(
        {
            "rmse_level": (("source", "lead", "z"), level),
            "rmse_wall": (("source", "lead", "wall_bin"), wall),
            "u_state": ("lead", paris.inflow(cfg, case)[paris.START + leads]),
        },
        coords={
            "source": list(models),
            "lead": leads,
            "z": z,
            "wall_lo": ("wall_bin", edges[:-1]),
            "wall_hi": ("wall_bin", edges[1:]),
        },
        attrs={k: float(ref[k]) for k in ("H", "z_c", "k_c", "U_in")},
    )
    tmp = out.with_suffix(".tmp")
    ds.to_netcdf(tmp)
    tmp.rename(out)


def run(cfg: DictConfig) -> None:
    opts = cfg.get("paris_long", {}) or {}
    for case in opts.get("cases", None) or paris.cases(cfg):
        run_case(cfg, str(case))


@hydra.main(  # type: ignore[misc, unused-ignore]
    version_base=None, config_path="configs", config_name="scales"
)
def main(cfg: DictConfig) -> None:
    run(cfg)


if __name__ == "__main__":
    main()
