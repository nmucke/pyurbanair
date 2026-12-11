"""Spectra, profiles and distributions of the time-stepper rollouts, with the
definitions and axes of the autoencoder and generator figures (plot_ae.py,
plot_fm_spectra.py, plot_fm_pdfs.py; manuscripts/scales_copy/appendices/metrics.tex).

    OMP_NUM_THREADS=4 pixi run -e dev --as-is python papers/SCALES_experiments/plot_stepper_stats.py
    ... plot_stepper_stats.py +stepper_stats.only=[spectra] +stepper_stats.workers=2

Config: configs/scales.yaml (`results_dir`, `split`, `rollout_extra.bulk_dir`,
`rollout_extra.setups`, `rollout_extra.paris`). One row per setup of
plot_stepper_metrics.TITLES, then Paris ("Paris (zero-shot)": its three cases
pooled as the trajectories of a setup, every model zero-shot, dashed), and two
time windows:

  first 250 s  leads 1-50, the window of the rollout table, from the full
               states of the 50-step rollouts {results_dir}/rollout/<setup>/
               rollouts/<label>/sample_XXXX.nc (every model of its config.yaml
               `display_names`; Barcelona: zero-shot and fine-tuned) and uDALES'
               frames of the setup's data folder
  late         the last `late_blocks` lead blocks of the full-length rollouts
               (UrbanTALES 300-590 s, Barcelona 30-60 min), from the reductions
               {rollout_extra.bulk_dir}/<setup>/<folder>/traj_XX.nc of every
               folder of plot_stepper_metrics.model_sources (further folders,
               e.g. `SSRolling (zero-shot)`, are picked up when they appear)
  Paris        both windows from compute_paris_stats.py (leads 1-50 streamed
               from the full states; late = the last `late_blocks` blocks of
               leads, read from the reductions: the second half), on the
               wavenumber axes of the other rows; without its caches the
               figures are drawn without the Paris row (a warning says so)

Definitions (one per quantity, as the metrics appendix):

  spectra   compute_ae.line_spectra: one-sided 1D spectra of single states on
            fully fluid lines, line mean removed, no time mean removed; mean
            over the lines and the states of the window, pooled over the
            trajectories on the wavenumbers of the smallest domain with the
            lines as weights (as fig:ae-spectra). Late window: per lead from
            plot_stepper_metrics.reduce_source, E_u + E_v + E_w along y over
            all levels above the buildings when every source of the row has
            traj_XX_spectra.nc (read_spectra), else at the canopy-top level
            k_c only (the panel says so)
  profiles  plane means over the fluid cells of the time-mean u, the resolved
            TKE and -<u'w'>, each about the source's own per-cell mean of the
            window; late: block_cov of the late blocks (295 s blocks on
            UrbanTALES, 10 min blocks on Barcelona), weighted by their leads
  PDFs      plot_fm_pdfs' quantities and bins at z = 2 m and k_c, counts summed
            over the states and the trajectories: |u|, the fluctuations u', v',
            w' about the source's own per-cell window mean (fluid cells), and
            the vorticity components and magnitude (plot_fm_pdfs.gradients on
            the cells of gradient_mask)

Velocities are in units of U_in, the trajectory-mean inflow speed, and the
vorticity in U_in / H (H: mean building height). Spectra are dimensional, as
in fig:ae-spectra. Colour = model, solid = UrbanTALES or fine-tuned, dashed =
zero-shot (plot_stepper_metrics.sty).

Caches (redone when their inputs change; used as they are when the raw
rollouts are gone, as for UrbanTALES and Barcelona now):
  {results_dir}/rollout_figs/stats_parts/<setup>/window_XXXX.nc     per trajectory
  {results_dir}/rollout_figs/stats_parts/<setup>/late/<folder>.nc   per folder
  {results_dir}/rollout_figs/paris/<case>/stats_window.nc, stats_late.nc
                                       Paris (written by compute_paris_stats.py)

Figures (manuscripts/scales_copy/figures/results/stepper/stepper_stats_*.pdf + .png):
  spectra             E_u + E_v + E_w along y above the buildings and its ratio
                      to uDALES, first 250 s and late (main text)
  spectra_components  the five panels of fig:ae-spectra over the first 250 s
  profiles            mean u, TKE, -<u'w'> over the first 250 s and the late TKE
  pdf_speed           PDFs of |u| / U_in at 2 m and k_c, first 250 s and late
  pdf_fluctuations    PDFs of u', v', w' at 2 m and k_c, first 250 s
  pdf_vorticity       PDFs of the vorticity components and magnitude at 2 m
                      and k_c, first 250 s
"""

from __future__ import annotations

import json
import logging
import multiprocessing as mp
import pathlib
import sys
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Iterable

import hydra
import matplotlib.pyplot as plt
import numpy as np
import paris
import plot_rollout as pr
import plot_stepper_metrics as psm
import style
import xarray as xr
from compute_ae import line_spectra, to_common_k
from compute_rollout_aligned import band_db
from matplotlib.lines import Line2D
from omegaconf import DictConfig, OmegaConf
from plot_ae import BAND_NAMES, SPECTRA_PANELS, height_marks, ratio_axis, spectrum_marks
from plot_fm_distributions import density
from plot_fm_pdfs import EDGES, gradient_mask, gradients, xlim_from

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "utils"))
import surrogate_metrics as sm  # noqa: E402

PREFIX = "stepper_stats_"
TRUTH = "uDALES"
COMPONENTS = ("u", "v", "w")
LEVELS = ("pedestrian", "canopy_top")
LEVEL_LABEL = {"pedestrian": r"$z = 2$ m", "canopy_top": r"canopy top $k_c$"}
LEVEL_SHORT = {"pedestrian": r"$z = 2$ m", "canopy_top": r"$k_c$"}
WINDOW = "first 250 s"
PARIS = "paris"
# Rows: the setups of plot_stepper_metrics and Paris (compute_paris_stats.py; every model zero-shot).
TITLES = psm.TITLES | {PARIS: "Paris (zero-shot)"}
LATE = {
    "realistic": "300–590 s",
    "barcelona": "30–60 min",
}  # + PARIS: late_label in run


def late_label(first: int, last: int) -> str:
    """The late window of leads first..last as in LATE (minutes from half an hour on)."""
    lo, hi = psm.DT * first, psm.DT * last
    return f"{lo / 60:.0f}–{hi / 60:.0f} min" if lo >= 1800 else f"{lo:.0f}–{hi:.0f} s"


PROFILES = {
    "mean_u": (r"$\langle\bar u\rangle/U_\mathrm{in}$", 1),
    "tke": (r"$\langle\mathrm{TKE}\rangle/U_\mathrm{in}^2$", 2),
    "uw": (r"$-\langle u'w'\rangle/U_\mathrm{in}^2$", 2),
}
W = style.TEXT_WIDTH


# ---------------------------------------------------------------------------
# Reductions
# ---------------------------------------------------------------------------


def fingerprint(paths: list[pathlib.Path]) -> str | None:
    """The inputs' modification times; None when one of them is gone (the raw
    data moved away): a cache is then used as it is."""
    if not all(p.exists() for p in paths):
        return None
    return json.dumps([[str(p), p.stat().st_mtime_ns] for p in paths])


def cached(path: pathlib.Path, inputs: str | None) -> xr.Dataset | None:
    if path.exists():
        with xr.open_dataset(path) as ds:
            if inputs is None or ds.attrs["inputs"] == inputs:
                return ds.load()
    return None


def plane_mean(a: np.ndarray, fluid: np.ndarray) -> np.ndarray:
    """(z,) mean over the fluid cells of each level of a (z, y, x) field."""
    return np.where(fluid, a, 0.0).sum(axis=(1, 2)) / fluid.sum(axis=(1, 2))


def window_statistics(
    frames: Iterable[np.ndarray],
    fluid: np.ndarray,
    spacing: tuple[float, float, float],
    u_in: float,
    h: float,
) -> dict[str, tuple]:
    """Every statistic of the (3, z, y, x) states of one source over one
    window (see the module docstring), as xarray variables. Streamed: one
    state at a time (a (T, 3, z, y, x) array iterates over its states), with
    the per-cell moments as running float64 sums and the two PDF levels of
    every state kept for the fluctuations about the window mean."""
    k_c = sm.canopy_level(fluid)
    bands = {"canopy": np.arange(k_c), "above": np.arange(k_c, fluid.shape[0])}
    levels = [0, k_c]
    masks = [gradient_mask(fluid, k) for k in levels]
    hist = {
        q: np.zeros((2, *shape, len(EDGES[q]) - 1))
        for q, shape in (
            ("speed", ()),
            ("fluct", (3,)),
            ("vort", (3,)),
            ("vort_mag", ()),
        )
    }
    spec: dict[tuple[str, str], list] = {
        (axis, b): [0.0, 0] for axis in "xy" for b in bands
    }
    s1 = s2 = s_uw = None
    planes = []

    def level_histograms(frame: np.ndarray) -> None:
        grad = gradients(frame, spacing, levels)
        for li, k in enumerate(levels):
            x = frame[:, k][:, fluid[k]].astype(np.float64) / u_in
            hist["speed"][li] += np.histogram(
                np.sqrt((x**2).sum(axis=0)), EDGES["speed"]
            )[0]
            a = grad[li][:, :, masks[li]]
            vort = (
                np.stack([a[2, 1] - a[1, 2], a[0, 2] - a[2, 0], a[1, 0] - a[0, 1]])
                * h
                / u_in
            )
            hist["vort_mag"][li] += np.histogram(
                np.sqrt((vort**2).sum(axis=0)), EDGES["vort_mag"]
            )[0]
            for c in range(3):
                hist["vort"][li, c] += np.histogram(vort[c], EDGES["vort"])[0]

    # The spectra and histograms of a state on threads (numpy releases the GIL), the moments here.
    with ThreadPoolExecutor(3) as pool:
        for frame in frames:
            jobs = {
                key: pool.submit(
                    line_spectra,
                    frame,
                    fluid,
                    bands[key[1]],
                    key[0],
                    spacing[2] if key[0] == "x" else spacing[1],
                )
                for key in spec
            }
            pdfs = pool.submit(level_histograms, frame)
            f = frame.astype(np.float64)
            if s1 is None:
                s1, s2, s_uw = np.zeros_like(f), np.zeros_like(f), np.zeros_like(f[0])
            s1 += f
            s2 += f**2
            s_uw += f[0] * f[2]
            del f
            planes.append(frame[:, levels])
            for key, job in jobs.items():
                _, e, spec[key][1] = job.result()
                spec[key][0] = spec[key][0] + e
            pdfs.result()
    n_t = len(planes)
    assert s1 is not None and s2 is not None and s_uw is not None
    out: dict[str, tuple] = {}
    for (axis, b), (total, n) in spec.items():
        out[f"spec_{axis}_{b}"] = (("component", f"k{axis}"), total / max(n, 1) / n_t)
        out[f"lines_{axis}_{b}"] = ((), n)
    mean = s1 / n_t
    var = s2 / n_t - mean**2
    uw = s_uw / n_t - mean[0] * mean[2]
    prof = [
        plane_mean(mean[0], fluid) / u_in,
        plane_mean(0.5 * var.sum(axis=0), fluid) / u_in**2,
        -plane_mean(uw, fluid) / u_in**2,
    ]
    out["profile"] = (("quantity", "z"), np.array(prof))
    mean_levels = mean[:, levels].astype(np.float32)
    for p in planes:
        prime = p - mean_levels
        for li, k in enumerate(levels):
            for c in range(3):
                hist["fluct"][li, c] += np.histogram(
                    prime[c, li][fluid[k]] / u_in, EDGES["fluct"]
                )[0]
    for q, v in hist.items():
        out[f"hist_{q}"] = (
            (
                ("level", "component", f"{q}_bin")
                if v.ndim == 3
                else ("level", f"{q}_bin")
            ),
            v,
        )
    return out


def reduce_window(args: tuple[str, int, dict[str, str], str, float, str]) -> None:
    """One trajectory of a setup: `window_statistics` of uDALES and of every
    50-step rollout (display name -> file), written to `path`."""
    state_file, sample, rollouts, path, u_in, inputs = args
    with xr.open_dataset(next(iter(rollouts.values()))) as ds:
        start, n = int(ds.attrs["start"]), ds.sizes["time"]
    with xr.open_dataset(state_file) as ds:
        fluid = ds["blanking"].values == 0
        spacing = tuple(
            float(np.median(np.diff(ds[d].values))) for d in ("zt", "yt", "xt")
        )
        truth = np.stack(
            [
                ds[c].isel(time=slice(start + 1, start + 1 + n)).values
                for c in COMPONENTS
            ],
            axis=1,
        )
    h = sm.mean_building_height(fluid, spacing[0])
    rows = [
        xr.Dataset(window_statistics(truth, fluid, spacing, u_in, h)).expand_dims(
            source=[TRUTH]
        )
    ]
    del truth
    for name, file in rollouts.items():
        with xr.open_dataset(file) as ds:
            fields = np.stack([ds[c].values for c in COMPONENTS], axis=1)
        rows.append(
            xr.Dataset(window_statistics(fields, fluid, spacing, u_in, h)).expand_dims(
                source=[name]
            )
        )
        del fields
    out = window_dataset(rows, fluid, spacing)
    out.attrs = dict(
        inputs=inputs,
        sample=sample,
        U_in=u_in,
        H=h,
        k_c=sm.canopy_level(fluid),
        dz=spacing[0],
    )
    out.to_netcdf(path)
    print(f"[window] {path}", flush=True)


def window_dataset(
    rows: list[xr.Dataset], fluid: np.ndarray, spacing: tuple[float, float, float]
) -> xr.Dataset:
    """The `window_statistics` of the sources (rows with a source dimension) with their coordinates."""
    out = xr.concat(rows, "source")
    for axis, d in (("x", spacing[2]), ("y", spacing[1])):
        size = fluid.shape[2] if axis == "x" else fluid.shape[1]
        out = out.assign_coords(
            {f"k{axis}": 2 * np.pi * np.fft.rfftfreq(size, d=d)[1:]}
        )
    return out.assign_coords(
        component=list(COMPONENTS), level=list(LEVELS), quantity=list(PROFILES)
    )


def load_windows(cfg: DictConfig, setup: str, workers: int) -> list[xr.Dataset]:
    """The window reductions of every trajectory of a setup (cached)."""
    run_dir = REPO / cfg.results_dir / "rollout" / setup
    names = OmegaConf.load(run_dir / "config.yaml").display_names
    data = REPO / cfg.rollout_extra.setups[setup].data_dir / "state" / cfg.split
    parts = REPO / cfg.results_dir / "rollout_figs" / "stats_parts" / setup
    parts.mkdir(parents=True, exist_ok=True)
    samples = sorted(
        int(p.stem[-4:])
        for p in (run_dir / "rollouts" / next(iter(names))).glob("sample_*.nc")
    )
    samples = samples or sorted(
        int(p.stem[-4:]) for p in parts.glob("window_*.nc")
    )  # cache only
    jobs, paths = [], []
    for s in samples:
        rollouts = {
            str(name): str(run_dir / "rollouts" / label / f"sample_{s:04d}.nc")
            for label, name in names.items()
        }
        state = data / f"sample_{s:04d}.nc"
        inputs = fingerprint([state, *map(pathlib.Path, rollouts.values())])
        paths.append(parts / f"window_{s:04d}.nc")
        if cached(paths[-1], inputs) is None:
            jobs.append(
                (
                    str(state),
                    s,
                    rollouts,
                    str(paths[-1]),
                    float(psm.INFLOW[setup][s].mean()),
                    inputs,
                )
            )
    if jobs:
        with mp.get_context("forkserver").Pool(min(workers, len(jobs))) as pool:
            pool.map(reduce_window, jobs, chunksize=1)
    return [xr.load_dataset(p) for p in paths]


def late_row(
    path: pathlib.Path, fluid: np.ndarray, u_in: float, late_blocks: int
) -> tuple[dict[str, tuple], int]:
    """The late-window TKE profile (block_cov of the last `late_blocks` blocks,
    weighted by their leads) and speed histograms at 2 m and k_c (planes) of
    one traj_XX.nc, and the index of its first late lead."""
    with xr.open_dataset(path) as ds:
        count = ds["block_count"].values
        first = int(count[:-late_blocks].sum())
        weight = count[-late_blocks:] / count[-late_blocks:].sum()
        var = (
            ds["block_cov"]
            .sel(pair=["uu", "vv", "ww"])
            .isel(block=slice(-late_blocks, None))
            .values
        )
        tke = np.tensordot(weight, 0.5 * var.sum(axis=1, dtype=np.float64), axes=1)
        planes = (
            ds["planes"].isel(lead=slice(first, None)).values.astype(np.float64) / u_in
        )
        levels = ds["level"].values
    speed = np.sqrt((planes**2).sum(axis=1))  # (lead, level, y, x)
    row = {
        "profile_tke": ("z", plane_mean(tke, fluid) / u_in**2),
        "hist_speed": (
            ("level", "speed_bin"),
            np.array(
                [
                    np.histogram(speed[:, li][:, fluid[k]], EDGES["speed"])[0]
                    for li, k in enumerate(levels)
                ]
            ).astype(float),
        ),
    }
    return row, first


def load_late(cfg: DictConfig, setup: str, folder: str) -> xr.Dataset:
    """(traj, ...) late-window reductions of one folder of full-length
    rollouts: the TKE profile (block_cov of the late blocks), the speed
    histograms at 2 m and k_c (planes), and from plot_stepper_metrics.
    reduce_source the mean spanwise spectrum over the late leads at k_c
    (spec_kc) and, with the per-lead spectra files, over all levels above the
    buildings (spec_all). Cached per folder."""
    bulk = pathlib.Path(cfg.rollout_extra.bulk_dir) / setup
    files = sorted((bulk / folder).glob("traj_[0-9][0-9].nc"))
    spectra = sorted(
        (bulk / ("truth" if folder == TRUTH else folder)).glob("traj_*_spectra.nc")
    )
    inputs = fingerprint([*files, *spectra]) if files else None
    cache = (
        REPO
        / cfg.results_dir
        / "rollout_figs"
        / "stats_parts"
        / setup
        / "late"
        / f"{folder}.nc"
    )
    hit = cached(cache, inputs)
    if hit is not None:
        return hit
    states = sorted(
        (REPO / cfg.rollout_extra.setups[setup].data_dir / "state" / cfg.split).glob(
            "sample_*.nc"
        )
    )
    late_blocks = int(cfg.rollout_extra.setups[setup].late_blocks)
    long = psm.reduce_source(cfg, setup, folder)
    rows = []
    for path in files:
        traj = int(path.stem[-2:])
        u_in = float(psm.INFLOW[setup][traj].mean())
        with xr.open_dataset(states[traj]) as st:
            fluid = st["blanking"].values == 0
        row, first = late_row(path, fluid, u_in, late_blocks)
        one = long.sel(traj=traj).isel(lead=slice(first, None))
        for which in ("kc", "all"):
            if f"spec_{which}" in one:
                k = one[f"k_{which}"].values
                ok = np.isfinite(k) & (k > 0)
                row[f"spec_{which}"] = (
                    f"kidx_{which}",
                    one[f"spec_{which}"].mean("lead").values[ok],
                )
                row[f"k_{which}"] = (f"kidx_{which}", k[ok])
        one = xr.Dataset(row)
        one = one.assign_coords(
            {d: np.arange(n) for d, n in one.sizes.items() if d.startswith("kidx")}
        )
        rows.append(one.expand_dims(traj=[traj]))
        print(f"[late] {setup} {folder} traj {traj:02d}", flush=True)
    out = xr.concat(rows, "traj", join="outer").assign_coords(level=list(LEVELS))
    out.attrs["inputs"] = inputs
    cache.parent.mkdir(parents=True, exist_ok=True)
    out.to_netcdf(cache)
    return out


def load_paris(cfg: DictConfig) -> tuple[list[xr.Dataset], dict[str, xr.Dataset]]:
    """The Paris parts of compute_paris_stats.py: the cases as the trajectories
    of a setup (window per case; late per source with the cases along traj)."""
    cases = paris.cases(cfg)
    windows = [
        xr.load_dataset(paris.cache_dir(cfg, c) / "stats_window.nc") for c in cases
    ]
    late_all = [
        xr.load_dataset(paris.cache_dir(cfg, c) / "stats_late.nc") for c in cases
    ]
    late = {
        str(s): xr.concat(
            [
                d.sel(source=s, drop=True).expand_dims(traj=[i])
                for i, d in enumerate(late_all)
            ],
            "traj",
        )
        for s in late_all[0].source.values
    }
    return windows, late


def has_paris(cfg: DictConfig) -> bool:
    missing = [
        c
        for c in paris.cases(cfg)
        for f in ("stats_window.nc", "stats_late.nc")
        if not (paris.cache_dir(cfg, c) / f).exists()
    ]
    if missing:
        logging.warning(
            "no Paris row: compute_paris_stats.py has not written %s",
            sorted(set(missing)),
        )
    return not missing


def load_setup(cfg: DictConfig, setup: str, workers: int) -> dict[str, Any]:
    """The reductions of one setup: `windows` (per trajectory) and `late`
    (display name -> reductions; uDALES first), with the building heights."""
    if setup == PARIS:
        windows, late = load_paris(cfg)
    else:
        windows = load_windows(cfg, setup, workers)
        late = {TRUTH: load_late(cfg, setup, psm.TRUTH_DIR)}
        sources = {
            name: folders[0] for name, folders in psm.model_sources(cfg, setup).items()
        }
        if (
            not sources
        ):  # cache only: the folders of the cached late parts, named as model_sources does
            folders = [
                p.stem
                for p in (
                    REPO
                    / cfg.results_dir
                    / "rollout_figs"
                    / "stats_parts"
                    / setup
                    / "late"
                ).glob("*.nc")
            ]
            sources = {
                psm.long_name(setup, f): f for f in folders if f != psm.TRUTH_DIR
            }
        for name in sorted(sources, key=psm.order_key):
            late[name] = load_late(cfg, setup, sources[name])
    heights = xr.Dataset(
        {
            "mean_building_height": ("traj", [w.attrs["H"] for w in windows]),
            "max_building_height": (
                "traj",
                [w.attrs["k_c"] * w.attrs["dz"] for w in windows],
            ),
        }
    )
    return dict(windows=windows, late=late, heights=heights)


def check_table(cfg: DictConfig, setup: str, windows: list[xr.Dataset]) -> None:
    """The 16-32 m band of the window spectra against the rollout table's
    small-eddy energy (aligned.nc; Paris: compute_paris_table.py's
    table_fields.json of each case); a warning if they differ."""
    if setup == PARIS:
        for w, case in zip(windows, paris.cases(cfg)):
            path = paris.cache_dir(cfg, case) / "table_fields.json"
            if not path.exists():
                logging.warning(
                    "Paris %s: no %s to check the small-eddy energy against",
                    case,
                    path.name,
                )
                continue
            e = w["spec_y_above"].sum("component")
            table = json.loads(path.read_text())["sources"]
            for name, folder in paris.folders(cfg).items():
                mine = band_db(
                    w["ky"].values,
                    e.sel(source=folder).values,
                    e.sel(source=TRUTH).values,
                )
                if abs(mine - table[name]["small_eddy_db"]) > 0.01:
                    logging.warning(
                        "Paris %s %s: small-eddy energy %.3f dB, table %.3f dB",
                        case,
                        name,
                        mine,
                        table[name]["small_eddy_db"],
                    )
        return
    run_dir = REPO / cfg.results_dir / "rollout" / setup
    names = OmegaConf.load(run_dir / "config.yaml").display_names
    with xr.open_dataset(run_dir / "aligned.nc") as al:
        for w in windows:
            e = w["spec_y_above"].sum("component")
            for label, name in names.items():
                mine = band_db(
                    w["ky"].values,
                    e.sel(source=name).values,
                    e.sel(source=TRUTH).values,
                )
                table = float(
                    al["small_eddy_db"].sel(sample=w.attrs["sample"], source=label)
                )
                if abs(mine - table) > 0.01:
                    logging.warning(
                        "%s %s sample %d: small-eddy energy %.3f dB, table %.3f dB",
                        setup,
                        name,
                        w.attrs["sample"],
                        mine,
                        table,
                    )


# ---------------------------------------------------------------------------
# Pooling over the trajectories
# ---------------------------------------------------------------------------


def models_of(names: Any) -> list[str]:
    return sorted((str(n) for n in names if n != TRUTH), key=psm.order_key)


def pooled_spectrum(
    windows: list[xr.Dataset], source: str, axis: str, band: str, comp: str | None
) -> tuple[np.ndarray, np.ndarray]:
    """k and the spectrum of one source pooled over the trajectories on the
    wavenumbers of the smallest domain, weighted by the lines (as compute_ae)."""
    k_common = min((w[f"k{axis}"].values for w in windows), key=len)
    total, lines = 0.0, 0.0
    for w in windows:
        n = float(w[f"lines_{axis}_{band}"].sel(source=source))
        e = w[f"spec_{axis}_{band}"].sel(source=source)
        e = (e.sum("component") if comp is None else e.sel(component=comp)).values
        if n:
            total = total + n * to_common_k(w[f"k{axis}"].values, e[None], k_common)[0]
            lines += n
    return k_common, total / lines


def late_spectrum(
    late: dict[str, xr.Dataset], source: str
) -> tuple[np.ndarray, np.ndarray, bool]:
    """k, the trajectory-mean late spectrum of one source and whether it is
    over all levels above the buildings (every source of the row has the
    per-lead spectra) or at k_c only."""
    full = all("spec_all" in d for d in late.values())
    which = "all" if full else "kc"
    d = late[source]
    ks = [
        d[f"k_{which}"].values[i][np.isfinite(d[f"k_{which}"].values[i])]
        for i in range(d.sizes["traj"])
    ]
    k_common = min(ks, key=len)
    e = [
        to_common_k(k, d[f"spec_{which}"].values[i][None, : len(k)], k_common)[0]
        for i, k in enumerate(ks)
    ]
    return k_common, np.mean(e, axis=0), full


def counts(parts: list[xr.Dataset], var: str, **sel: Any) -> np.ndarray:
    return sum(p[var].sel(**sel).values for p in parts)


def late_counts(d: xr.Dataset, level: str) -> np.ndarray:
    return d["hist_speed"].sel(level=level).sum("traj").values


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def line(name: str) -> dict:
    return dict(
        lw=0.9,
        **{
            k: v
            for k, v in (pr.line(TRUTH) if name == TRUTH else psm.sty(name)).items()
            if k != "lw"
        },
    )


def handles(names: list[str]) -> list[Line2D]:
    return [Line2D([], [], label=TRUTH, **line(TRUTH)), *psm.handles(names)]


def save(fig: plt.Figure, name: str) -> None:
    style.save(fig, psm.FIGURES / f"{PREFIX}{name}.pdf")


def spectrum_pair(
    fig: plt.Figure,
    gs: Any,
    row: int,
    col: int,
    curves: dict[str, tuple[np.ndarray, np.ndarray]],
    latent: float,
    k_lim: tuple[float, float],
    top: float,
    text: bool,
) -> tuple[plt.Axes, plt.Axes]:
    """A spectrum panel with the ratio to uDALES below it (as plot_ae.plot_spectra)."""
    ax = fig.add_subplot(gs[3 * row, col])
    axr = fig.add_subplot(gs[3 * row + 1, col], sharex=ax)
    k, et = curves[TRUTH]
    ax.loglog(k, et, **line(TRUTH))
    out = False
    for name in models_of(curves):
        e = curves[name][1]
        ax.loglog(k, e, **line(name))
        axr.loglog(k, e / et, **line(name))
        out |= psm.is_lfno(name) and bool(
            np.nanmax(e / et) > top or np.nanmin(e / et) < 0.1
        )
    axr.axhline(1.0, color=style.SOURCE_COLORS["real"], lw=0.5)
    for a in (ax, axr):
        spectrum_marks(a, latent, 0.0, text=text and a is ax, y=0.97)
        a.tick_params(pad=1.5, labelsize=6.5)
        a.set_xlim(*k_lim)
        a.minorticks_off()
    ax.tick_params(labelbottom=False)
    ratio_axis(axr, top)
    ax.yaxis.set_major_locator(plt.LogLocator(numticks=4))
    ax.minorticks_off()
    lo = min(np.nanmin(c[1]) for n, c in curves.items() if not psm.is_lfno(n))
    hi = max(np.nanmax(c[1]) for n, c in curves.items() if not psm.is_lfno(n))
    ax.set_ylim(lo / 2, hi * 6)
    if out:
        pr.note(axr, "Local-FNO: beyond the axis")
    return ax, axr


def spectra_grid(n_rows: int, n_cols: int, wspace: float) -> tuple[plt.Figure, Any]:
    height = 1.85 * n_rows + 0.45
    fig = plt.figure(figsize=(W, height))
    gs = fig.add_gridspec(
        3 * n_rows - 1,
        n_cols,
        height_ratios=([2.2, 1.1, 0.5] * n_rows)[:-1],
        left=0.085,
        right=0.99,
        bottom=0.36 / height,
        top=1 - 0.62 / height,
        wspace=wspace,
        hspace=0.14,
    )
    return fig, gs


def k_range(data: dict[str, dict], axis: str) -> tuple[float, float]:
    ks = [
        w[f"k{axis}"].values
        for s, d in data.items()
        for w in d["windows"]
        if s != PARIS
    ]  # Paris on the same axes
    return min(k[0] for k in ks), max(k[-1] for k in ks)


def fig_spectra(data: dict[str, dict], latent: float) -> None:
    """Rows: setups; columns: first 250 s and late; E_u + E_v + E_w along y
    above the buildings with its ratio to uDALES."""
    fig, gs = spectra_grid(len(data), 2, 0.2)
    names: list[str] = []
    k_lim = k_range(data, "y")
    for r, (setup, d) in enumerate(data.items()):
        early = {
            str(s): pooled_spectrum(d["windows"], str(s), "y", "above", None)
            for s in d["windows"][0].source.values
        }
        late = {s: late_spectrum(d["late"], s)[:2] for s in d["late"]}
        full = late_spectrum(d["late"], TRUTH)[2]
        names += [*early, *late]
        for c, curves in enumerate((early, late)):
            ax, axr = spectrum_pair(
                fig, gs, r, c, curves, latent, k_lim, 10.0, text=r == 0 and c == 0
            )
            what = WINDOW if c == 0 else f"late, {LATE[setup]}"
            where = (
                "above buildings"
                if c == 0 or full
                else "canopy top $k_c$ only, provisional"
            )
            ax.text(
                0.03,
                0.06,
                f"{what}\n{where}",
                transform=ax.transAxes,
                fontsize=6,
                color="#555555",
                va="bottom",
                ha="left",
                linespacing=1.1,
            )
            if c == 0:
                ax.set_ylabel(r"$E(k)$ (m$^3$/s$^2$)", labelpad=1, fontsize=7)
                axr.set_ylabel("ratio", labelpad=1, fontsize=7)
                psm.row_label(ax, TITLES[setup], dx=-34)
            if r == len(data) - 1:
                axr.set_xlabel("$k_y$ (rad/m)", labelpad=1)
            else:
                axr.tick_params(labelbottom=False)
            style.panel_label(ax, "abcdefgh"[2 * r + c])
    psm.legend(
        fig, handles([n for n in names if n != TRUTH]), y=1 - 0.3 / fig.get_figheight()
    )
    save(fig, "spectra")


def fig_spectra_components(data: dict[str, dict], latent: float) -> None:
    """The panels of fig:ae-spectra over the first 250 s, rows = setups."""
    fig, gs = spectra_grid(len(data), len(SPECTRA_PANELS), 0.42)
    names: list[str] = []
    k_lim = {a: k_range(data, a) for a in "xy"}
    for r, (setup, d) in enumerate(data.items()):
        sources = [str(s) for s in d["windows"][0].source.values]
        names += sources
        for c, (axis, band, comp) in enumerate(SPECTRA_PANELS):
            curves = {
                s: pooled_spectrum(d["windows"], s, axis, band, comp) for s in sources
            }
            ax, axr = spectrum_pair(
                fig,
                gs,
                r,
                c,
                curves,
                latent,
                k_lim[axis],
                100.0 if comp == "v" else 10.0,
                text=r == 0 and c == 0,
            )
            if r == 0:
                what = "$u+v+w$" if comp is None else f"${comp}$"
                ax.set_title(
                    f"{what}, ${axis}$,\n{BAND_NAMES[band]}",
                    pad=3,
                    fontsize=7,
                    linespacing=1.0,
                )
            if c == 0:
                ax.set_ylabel(r"$E(k)$ (m$^3$/s$^2$)", labelpad=1, fontsize=7)
                axr.set_ylabel("ratio", labelpad=1, fontsize=7)
                psm.row_label(ax, TITLES[setup], dx=-34)
            if r == len(data) - 1:
                axr.set_xlabel(f"$k_{axis}$ (rad/m)", labelpad=1)
            else:
                axr.tick_params(labelbottom=False)
            style.panel_label(ax, "abcdefghijklmno"[r * len(SPECTRA_PANELS) + c])
    psm.legend(
        fig, handles([n for n in names if n != TRUTH]), y=1 - 0.3 / fig.get_figheight()
    )
    save(fig, "spectra_components")


def fit_x(ax: plt.Axes, curves: dict[str, np.ndarray], zero: bool) -> None:
    """x range of the profiles other than Local-FNO; a note if it leaves the axis."""
    vals = np.concatenate([v for n, v in curves.items() if not psm.is_lfno(n)])
    lo, hi = (0.0 if zero else np.nanmin(vals)), np.nanmax(vals)
    lo, hi = lo - (0.0 if zero else 0.06 * (hi - lo)), hi + 0.08 * (hi - lo)
    ax.set_xlim(lo, hi)
    if any(
        psm.is_lfno(n) and (np.nanmax(v) > hi or np.nanmin(v) < lo)
        for n, v in curves.items()
    ):
        pr.note(ax, "Local-FNO: beyond the axis")


def fig_profiles(data: dict[str, dict]) -> None:
    """Rows: setups; columns: mean u, TKE and -<u'w'> over the first 250 s and
    the TKE over the late window."""
    fig, axes = plt.subplots(
        len(data), 4, figsize=(W, 0.45 + 1.9 * len(data)), sharey=True, squeeze=False
    )
    names: list[str] = []
    for r, (setup, d) in enumerate(data.items()):
        z = (np.arange(d["windows"][0].sizes["z"]) + 0.5) * d["windows"][0].attrs["dz"]
        sources = [str(s) for s in d["windows"][0].source.values]
        names += [*sources, *d["late"]]
        for c, q in enumerate(PROFILES):
            curves = {
                s: np.mean(
                    [
                        w["profile"].sel(source=s, quantity=q).values
                        for w in d["windows"]
                    ],
                    axis=0,
                )
                for s in sources
            }
            for s in (*models_of(curves), TRUTH):
                axes[r, c].plot(curves[s], z, **line(s))
            fit_x(axes[r, c], curves, zero=q != "mean_u")
        curves = {s: v["profile_tke"].mean("traj").values for s, v in d["late"].items()}
        for s in (*models_of(curves), TRUTH):
            axes[r, 3].plot(curves[s], z, **line(s))
        fit_x(axes[r, 3], curves, zero=True)
        for c, ax in enumerate(axes[r]):
            height_marks(ax, d["heights"], label=r == 0 and c == 3, left=True)
            ax.set_ylim(0, z[-1] + d["windows"][0].attrs["dz"] / 2)
            ax.xaxis.set_major_locator(plt.MaxNLocator(4))
            ax.tick_params(pad=1.5)
            ax.set_xlabel(
                list(PROFILES.values())[c][0] if c < 3 else PROFILES["tke"][0],
                labelpad=1,
            )
            ax.set_title(WINDOW if c < 3 else f"late, {LATE[setup]}", fontsize=7, pad=3)
        axes[r, 0].set_ylabel("height (m)", labelpad=1)
        psm.row_label(axes[r, 0], TITLES[setup])
    psm.tags(axes)
    fig.tight_layout(h_pad=1.0, w_pad=0.6)
    psm.legend(fig, handles([n for n in names if n != TRUTH]))
    save(fig, "profiles")


def pdf_lines(ax: plt.Axes, curves: dict[str, np.ndarray], edges: np.ndarray) -> None:
    for s in (*models_of(curves), TRUTH):
        ax.plot(*density(curves[s], edges), **line(s))


def fig_pdf_speed(data: dict[str, dict]) -> None:
    """Rows: setups; columns: |u| / U_in at 2 m and k_c, first 250 s and late (as fig:fm-pdf-speed)."""
    fig, axes = plt.subplots(
        len(data), 4, figsize=(W, 0.45 + 1.55 * len(data)), sharex=True, squeeze=False
    )
    names: list[str] = []
    for r, (setup, d) in enumerate(data.items()):
        sources = [str(s) for s in d["windows"][0].source.values]
        names += [*sources, *d["late"]]
        for li, lev in enumerate(LEVELS):
            early = {
                s: counts(d["windows"], "hist_speed", source=s, level=lev)
                for s in sources
            }
            late = {s: late_counts(v, lev) for s, v in d["late"].items()}
            for c, (curves, what) in enumerate(
                ((early, WINDOW), (late, f"late, {LATE[setup]}"))
            ):
                ax = axes[r, 2 * li + c]
                pdf_lines(ax, curves, EDGES["speed"])
                top = max(
                    np.nanmax(density(v, EDGES["speed"])[1])
                    for n, v in curves.items()
                    if not psm.is_lfno(n)
                )
                ax.set_ylim(0, 1.15 * top)
                if any(
                    psm.is_lfno(n)
                    and np.nanmax(density(v, EDGES["speed"])[1]) > 1.15 * top
                    for n, v in curves.items()
                ):
                    pr.note(ax, "Local-FNO: beyond the axis")
                ax.set_title(f"{LEVEL_SHORT[lev]}, {what}", fontsize=7, pad=3)
                ax.tick_params(pad=1.5)
        axes[r, 0].set_ylabel("PDF", labelpad=1)
        psm.row_label(axes[r, 0], TITLES[setup])
    axes[0, 0].set_xlim(0, 1.6)
    for ax in axes[-1]:
        ax.set_xlabel(r"$|\mathbf{u}|/U_\mathrm{in}$", labelpad=1)
    psm.tags(axes)
    fig.tight_layout(h_pad=1.0, w_pad=0.6)
    psm.legend(fig, handles([n for n in names if n != TRUTH]))
    save(fig, "pdf_speed")


def fig_pdf_levels(
    data: dict[str, dict], cols: list[tuple[str, str | None, str]], name: str
) -> None:
    """Rows: setup x level (2 m, k_c); columns: (histogram, component, axis
    label); PDFs over the first 250 s on plot_fm_pdfs' bins and axes."""
    rows = [(setup, lev) for setup in data for lev in LEVELS]
    fig, axes = plt.subplots(
        len(rows),
        len(cols),
        figsize=(W, 0.45 + 1.2 * len(rows)),
        sharey=True,
        squeeze=False,
    )
    names: list[str] = []
    for r, (setup, lev) in enumerate(rows):
        windows = data[setup]["windows"]
        sources = [str(s) for s in windows[0].source.values]
        names += sources
        for c, (q, comp, label) in enumerate(cols):
            ax = axes[r, c]
            sel = dict(level=lev) | ({"component": comp} if comp else {})
            curves = {s: counts(windows, f"hist_{q}", source=s, **sel) for s in sources}
            pdf_lines(ax, curves, EDGES[q])
            floor = 1e-4 if q == "fluct" else 1e-5
            lim = xlim_from(
                [v for n, v in curves.items() if not psm.is_lfno(n)],
                EDGES[q],
                floor,
                q != "vort_mag",
            )
            ax.set_xlim(0 if q == "vort_mag" else lim[0], lim[1])
            ax.set_yscale("log")
            ax.set_ylim(floor, 50 if q == "fluct" else 5)
            ax.set_xlabel(label, labelpad=1)
            ax.tick_params(pad=1.5)
        axes[r, 0].set_ylabel(f"PDF, {LEVEL_LABEL[lev]}", labelpad=1)
        psm.row_label(axes[r, 0], TITLES[setup], dx=-32)
    psm.tags(axes)
    fig.tight_layout(h_pad=0.7, w_pad=0.5)
    psm.legend(fig, handles([n for n in names if n != TRUTH]))
    save(fig, name)


def fig_pdf_fluctuations(data: dict[str, dict]) -> None:
    """u', v', w' / U_in about each source's own window mean (as fig:fm-pdf-heights)."""
    fig_pdf_levels(
        data,
        [("fluct", c, rf"${c}'/U_\mathrm{{in}}$") for c in COMPONENTS],
        "pdf_fluctuations",
    )


def fig_pdf_vorticity(data: dict[str, dict]) -> None:
    """The vorticity components and magnitude x H / U_in (as fig:fm-pdf-vorticity)."""
    cols: list[tuple[str, str | None, str]] = [
        ("vort", c, rf"$\omega_{a} H/U_\mathrm{{in}}$")
        for c, a in zip(COMPONENTS, "xyz")
    ]
    fig_pdf_levels(
        data,
        [*cols, ("vort_mag", None, r"$|\boldsymbol{\omega}| H/U_\mathrm{in}$")],
        "pdf_vorticity",
    )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def run(cfg: DictConfig) -> None:
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    style.apply_style()
    opts = cfg.get("stepper_stats", {}) or {}
    only = set(opts.get("only", []) or [])
    info = REPO / cfg.results_dir / "ae" / "tadpole_ae_b_realistic" / "model.json"
    latent = float(json.loads(info.read_text())["latent_cell_m"])
    psm.FIGURES.mkdir(parents=True, exist_ok=True)
    psm.read_inflow(cfg)
    data = {}
    for setup in TITLES:
        if setup == PARIS and not has_paris(cfg):
            continue
        if setup == PARIS:
            LATE[PARIS] = late_label(*paris.late_leads(cfg))
        data[setup] = load_setup(cfg, setup, int(opts.get("workers", 2)))
        check_table(cfg, setup, data[setup]["windows"])
    figs = {
        "spectra": lambda: fig_spectra(data, latent),
        "spectra_components": lambda: fig_spectra_components(data, latent),
        "profiles": lambda: fig_profiles(data),
        "pdf_speed": lambda: fig_pdf_speed(data),
        "pdf_fluctuations": lambda: fig_pdf_fluctuations(data),
        "pdf_vorticity": lambda: fig_pdf_vorticity(data),
    }
    for name, fn in figs.items():
        if not only or name in only:
            fn()
            print(f"saved {PREFIX}{name}", flush=True)


@hydra.main(  # type: ignore[misc, unused-ignore]
    version_base=None, config_path="configs", config_name="scales"
)
def main(cfg: DictConfig) -> None:
    run(cfg)


if __name__ == "__main__":
    main()
