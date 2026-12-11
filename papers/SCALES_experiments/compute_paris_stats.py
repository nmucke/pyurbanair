"""Paris parts of plot_stepper_stats.py: the reductions of its two time windows
for each of the three Paris cases (paris.py), in the formats of the UrbanTALES
and Barcelona parts, so that a case enters the figures as one trajectory.

    bash .temp/paris_figs/heavy.sh pixi run -e dev --as-is python papers/SCALES_experiments/compute_paris_stats.py

Config: configs/scales.yaml (`rollout_extra.paris`: cases, models, late_blocks).
Reads, per case, the full states of leads 1-50 one at a time (paris.Fields:
traj_00_fields.nc of the four zero-shot models; uDALES from the per-lead copy
paris.truth_fields_file, or paris.Truth while that is not written) and the
reductions traj_00.nc of uDALES and the models. Writes, per case, in
{results_dir}/rollout_figs/paris/<case>/ (resumable; delete a file to redo it):

  stats_window/<source>.nc  plot_stepper_stats.window_statistics over leads 1-50
                            (first 250 s), streamed one state at a time
  stats_window.nc           those of uDALES and the models: the format of
                            stats_parts/<setup>/window_XXXX.nc
  stats_late.nc             (source, ...) the late window, the last `late_blocks`
                            lead blocks (the second half of the leads):
                            plot_stepper_stats.late_row (TKE profile from
                            block_cov, speed histograms from planes) and spec_kc,
                            the mean spanwise spectrum (plot_stepper_metrics.
                            line_spectrum) at the canopy-top level k_c over the
                            late leads, as the late parts of the other setups

Velocities are scaled by the case's trajectory-mean inflow speed (param file),
as psm.INFLOW is for the other setups.
"""

from __future__ import annotations

import json
import pathlib
import sys
from concurrent.futures import ThreadPoolExecutor
from typing import Iterator

import hydra
import numpy as np
import paris
import plot_stepper_metrics as psm
import xarray as xr
from omegaconf import DictConfig
from plot_stepper_stats import TRUTH, late_row, window_dataset, window_statistics

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "utils"))
import surrogate_metrics as sm  # noqa: E402


def truth_reader(cfg: DictConfig, case: str) -> paris.Fields | paris.Truth:
    path = paris.truth_fields_file(cfg, case)
    return paris.Fields(path) if path.exists() else paris.Truth(cfg, case)


def prefetched(
    reader: paris.Fields | paris.Truth, leads: range
) -> Iterator[np.ndarray]:
    """reader.lead(k) of the leads in order, the next one read on a thread while the caller works."""
    with ThreadPoolExecutor(1) as pool:
        job = pool.submit(reader.lead, leads[0])
        for k in leads[1:]:
            frame, job = job.result(), pool.submit(reader.lead, k)
            yield frame
        yield job.result()


def window_part(
    cfg: DictConfig,
    case: str,
    source: str,
    fluid: np.ndarray,
    spacing: tuple[float, float, float],
    u_in: float,
    h: float,
) -> xr.Dataset:
    path = paris.cache_dir(cfg, case) / "stats_window" / f"{source}.nc"
    if path.exists():
        return xr.load_dataset(path)
    reader = (
        truth_reader(cfg, case)
        if source == TRUTH
        else paris.Fields(paris.fields_file(cfg, case, source))
    )
    frames = prefetched(reader, range(1, paris.FIRST + 1))
    out = xr.Dataset(window_statistics(frames, fluid, spacing, u_in, h)).expand_dims(
        source=[source]
    )
    out.attrs["reader"] = type(reader).__name__
    reader.close()
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_netcdf(path.with_suffix(".tmp"))
    path.with_suffix(".tmp").rename(path)
    print(f"[window] {case} {source} ({out.attrs['reader']})", flush=True)
    return out


def late_part(
    cfg: DictConfig, case: str, folder: str, fluid: np.ndarray, u_in: float, k_c: int
) -> xr.Dataset:
    path = paris.reductions(cfg, case, folder)
    row, first = late_row(path, fluid, u_in, int(cfg.rollout_extra.paris.late_blocks))
    with xr.open_dataset(path) as ds:
        planes = (
            ds["planes"]
            .sel(level=k_c)
            .isel(lead=slice(first, None))
            .values.astype(np.float64)
        )
    k, e = psm.line_spectrum(planes, paris.DX)
    ok = k > 0
    row |= {
        "spec_kc": ("kidx_kc", e.astype(np.float32).mean(axis=0)[ok]),
        "k_kc": ("kidx_kc", k[ok]),
    }
    print(f"[late] {case} {folder}", flush=True)
    return xr.Dataset(row).assign_coords(kidx_kc=np.arange(int(ok.sum())))


def reduce_case(cfg: DictConfig, i: int, case: str) -> None:
    out_dir = paris.cache_dir(cfg, case)
    z, y, x = paris.grid(cfg, case)
    spacing = tuple(float(np.median(np.diff(c))) for c in (z, y, x))
    fluid = paris.fluid(cfg, case)
    u_in = float(paris.inflow(cfg, case).mean())
    h, k_c = sm.mean_building_height(fluid, spacing[0]), sm.canopy_level(fluid)
    sources = [TRUTH, *paris.folders(cfg).values()]
    if not (out_dir / "stats_late.nc").exists():
        late = xr.concat(
            [
                late_part(cfg, case, s, fluid, u_in, k_c).expand_dims(source=[s])
                for s in sources
            ],
            "source",
        )
        late.assign_coords(level=["pedestrian", "canopy_top"]).to_netcdf(
            out_dir / "stats_late.nc"
        )
    if not (out_dir / "stats_window.nc").exists():
        rows = [
            window_part(cfg, case, s, fluid, spacing, u_in, h)
            for s in (*sources[1:], TRUTH)
        ]
        out = window_dataset([rows[-1], *rows[:-1]], fluid, spacing)
        inputs = [
            (
                str(paris.truth_fields_file(cfg, case))
                if rows[-1].attrs["reader"] == "Fields"
                else str(paris.state_file(cfg, case))
            ),
            *(str(paris.fields_file(cfg, case, s)) for s in sources[1:]),
        ]
        out.attrs = dict(
            inputs=json.dumps(inputs),
            sample=i,
            case=case,
            U_in=u_in,
            H=h,
            k_c=k_c,
            dz=spacing[0],
        )
        out.to_netcdf(out_dir / "stats_window.nc")
        print(f"[window] {out_dir / 'stats_window.nc'}", flush=True)


def run(cfg: DictConfig) -> None:
    for i, case in enumerate(paris.cases(cfg)):
        reduce_case(cfg, i, case)


@hydra.main(  # type: ignore[misc, unused-ignore]
    version_base=None, config_path="configs", config_name="scales"
)
def main(cfg: DictConfig) -> None:
    run(cfg)


if __name__ == "__main__":
    main()
