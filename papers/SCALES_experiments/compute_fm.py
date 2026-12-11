"""Spin-up generator results for the SCALES paper: statistics of generated fields.

Config: papers/SCALES_experiments/configs/scales.yaml, block `generator` (and
`figures` for the snapshot of the qualitative figures).

    # GPU part, per trajectory under the campaign's GPU flock (taken by the
    # script itself, per source; do not wrap it in flock), then CPU summary
    pixi run -e cuda python papers/SCALES_experiments/compute_fm.py
    # quick check
    pixi run -e cuda python papers/SCALES_experiments/compute_fm.py \
        generator.max_trajectories=1 generator.snapshots_per_trajectory=3

Stages (`generator.stages`, run in this order):

  trajectories  per test trajectory of `data_dir`: `snapshots_per_trajectory`
                snapshots evenly spread in time (away from the ends) and,
                compared with them, the sources
                  real               the uDALES snapshots
                  real_shift<k>      the uDALES snapshots k saved steps (5 s)
                                     later: an independent realisation under
                                     nearly the same inflow (the sampling floor)
                  ae_recon           their autoencoder reconstruction (ceiling)
                  generated          `num_noise_seeds` draws per snapshot with
                                     the snapshot's inflow history and geometry
                  const_history      the latest inflow repeated over the history
                  shuffled_history   the history of another selected snapshot
                                     (a permutation over all trajectories)
                  mean_inflow        the training-mean inflow parameters
                  <sampler><k>       seed-0 draws with k steps of `sampler`
                                     (the step sweep, `generator.sweep`)
                The generated sources and the ablations share their noise seeds
                (common random numbers: only the conditioning differs). Writes
                `fm/traj/traj_XX.nc` (reduced statistics only; existing files
                are skipped, so a crash resumes) and `fm/slices/traj_XX.nc`
                (planes of the figure snapshot `figures.time_index`: uDALES,
                AE, `figure_draws_kept` of `figure_draws` draws, per-cell std
                over the draws and over the real window of +-`diversity_window`
                saved steps, and the x-z plane through the tallest building).
  barcelona     the same planes for `generator.barcelona` (zero-shot: the
                generator never saw Barcelona), for the combined field figure.
  timing        seconds per sample (batch 1, decoding included, median of
                `timing.repeats`) and peak GPU memory per sampler / step count,
                and the autoencoder's encode + decode alone, on the largest test
                grid; `fm/timing.json`.
  summarize     (CPU) per-trajectory scalars of every source and their mean /
                std / min / max across trajectories (all, seen, unseen),
                `fm/summary.json`; pooled curves `fm/pooled.nc`; the training
                curve and parameter counts, `fm/training.json`.

Definitions (all on fluid cells, m/s; per trajectory, every source compared
with that trajectory's `real`; a generated source is scored per noise seed,
12 samples like `real`, and the seeds averaged):

  profile_rmse / rms_profile_rmse  RMSE over u, v, w and levels of the mean /
                     fluctuation-RMS profiles (level mean and RMS over the
                     samples and the level's fluid cells), weighted by the
                     fluid cells per level (appendices/generator_results.tex)
  w1, w1_<c>         1-Wasserstein distance of the fluid-cell values of u_c,
                     from `values_per_level` cells per level (the same cells
                     for every source) weighted by fluid cells per level
  w1_fluct           the same about each sample's level mean
  lsd_<d>_<band>_uvw log-spectral distance (dB) of the u+v+w 1-D spectra along
                     d = x, y, band = canopy (levels with a solid cell) or above
                     (compute_ae.line_spectra / log_spectral_distance: the
                     autoencoder tables' definitions); lsd = mean of x and y
                     above the canopy
  eratio_small_<d>_<band>_uvw  energy at wavelengths below 8 cells over uDALES'
  div_ratio, enstrophy_ratio   RMS divergence and mean |omega|^2 over uDALES'
                     on the interior cells (compute_ae.physics_sums)
  tke_ratio, tke_rel_rmse, mean_rel_l2  resolved TKE 0.5 sum_c var(u_c) per
                     cell over the 12 snapshots of one seed, its ratio and
                     relative L2 error vs uDALES', and the relative L2 error of
                     the 12-snapshot mean field (compute_ae.temporal_sums)
  stress_rmse        RMSE of the six Reynolds-stress profiles across samples
                     (generator_evaluation.reynolds_stresses), m^2/s^2
  spread             mean pairwise RMS distance between the draws of one history
                     over that between the uDALES snapshots of the trajectory
  short_var_ratio    per-cell variance over the draws of one history over the
                     per-cell variance 0.5 (u_t - u_{t+k})^2 of uDALES snapshot
                     pairs `reference_offset` steps apart (fluid-cell mean)
  dist_ratio         RMS distance of a draw to its own uDALES snapshot over that
                     of the uDALES snapshot `reference_offset` steps later
"""

from __future__ import annotations

import json
import os
import pathlib
import sys
import time
from typing import Any, Sequence

import hydra
import numpy as np
import xarray as xr
from compute_ae import (
    band_energy_ratio,
    gpu_lock,
    line_spectra,
    log_spectral_distance,
    physics_sums,
    seen_in_training,
    set_decode_mode,
    temporal_sums,
    to_common_k,
    write_json,
)
from neural_surrogates import generator_evaluation as ge
from omegaconf import DictConfig

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "utils"))

import surrogate_metrics as sm  # noqa: E402

COMPONENTS = ("u", "v", "w")
ABLATIONS = ("const_history", "shuffled_history", "mean_inflow")
SEEDED = ("generated", *ABLATIONS)
BANDS = ("canopy", "above")
DIRECTIONS = ("x", "y")
PAIRS = tuple(f"{COMPONENTS[i]}{COMPONENTS[j]}" for i, j in ge.STRESS_PAIRS)
# Velocity values are stored as int16 in mm/s.
PACK = 1e-3


# ---------------------------------------------------------------------------
# Pure helpers (numpy only; unit-tested on synthetic fields)
# ---------------------------------------------------------------------------


def select_times(n_times: int, k: int) -> list[int]:
    """`k` snapshot indices spread evenly over a trajectory, away from its ends."""
    return sorted({int(round(t)) for t in np.linspace(0, n_times - 1, k + 2)[1:-1]})


def shifted_times(times: Sequence[int], offset: int, n_times: int) -> list[int]:
    """`times` moved `offset` steps later, or earlier where that leaves the run."""
    return [t + offset if t + offset < n_times else t - offset for t in times]


def level_cells(
    fluid: np.ndarray, per_level: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Up to `per_level` random fluid cells per z level: flat indices, their
    level and weight (fluid cells of the level / cells drawn there), so that
    weighted statistics of the drawn values estimate those of all fluid cells."""
    idx, lev, wt = [], [], []
    flat = fluid.reshape(fluid.shape[0], -1)
    for z in range(fluid.shape[0]):
        cells = np.flatnonzero(flat[z])
        if cells.size == 0:
            continue
        pick = np.sort(rng.choice(cells, min(per_level, cells.size), replace=False))
        idx.append(z * flat.shape[1] + pick)
        lev.append(np.full(pick.size, z))
        wt.append(np.full(pick.size, cells.size / pick.size))
    return np.concatenate(idx), np.concatenate(lev), np.concatenate(wt)


def weighted_w1(
    a: np.ndarray,
    b: np.ndarray,
    wa: np.ndarray | None = None,
    wb: np.ndarray | None = None,
) -> float:
    """1-Wasserstein distance int |F_a - F_b| dx between weighted 1-D samples
    (uniform weights if None); a translation by d gives |d|."""
    a, b = np.asarray(a, np.float64).ravel(), np.asarray(b, np.float64).ravel()
    if a.size == 0 or b.size == 0:
        return float("nan")
    wa = np.ones(a.size) if wa is None else np.asarray(wa, np.float64).ravel()
    wb = np.ones(b.size) if wb is None else np.asarray(wb, np.float64).ravel()
    ia, ib = np.argsort(a), np.argsort(b)
    a, wa, b, wb = a[ia], wa[ia], b[ib], wb[ib]
    ca = np.cumsum(wa) / wa.sum()
    cb = np.cumsum(wb) / wb.sum()
    support = np.sort(np.concatenate([a, b]))
    fa = np.concatenate([[0.0], ca])[np.searchsorted(a, support[:-1], side="right")]
    fb = np.concatenate([[0.0], cb])[np.searchsorted(b, support[:-1], side="right")]
    return float(np.sum(np.abs(fa - fb) * np.diff(support)))


def pair_distances(
    fields: np.ndarray, fluid: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """RMS fluid-cell distance (over u, v, w) of every pair i < j of (N, 3, ...)
    fields, and the index difference j - i of each pair."""
    vals = fields[:, :, fluid].reshape(len(fields), -1).astype(np.float64)
    d, lag = [], []
    for i in range(len(vals)):
        for j in range(i + 1, len(vals)):
            d.append(np.sqrt(np.mean((vals[i] - vals[j]) ** 2)))
            lag.append(j - i)
    return np.asarray(d), np.asarray(lag)


def rms_distance(a: np.ndarray, b: np.ndarray, fluid: np.ndarray) -> float:
    """RMS fluid-cell distance over u, v, w of two (3, ...) fields."""
    return float(np.sqrt(np.mean((a[:, fluid].astype(np.float64) - b[:, fluid]) ** 2)))


def level_mean(values: np.ndarray, fluid: np.ndarray) -> np.ndarray:
    """Fluid-cell mean per level of (..., z, y, x) values -> (..., z)."""
    m = fluid.astype(np.float64)
    return (values * m).sum(axis=(-2, -1)) / np.maximum(m.sum(axis=(-2, -1)), 1.0)


def sample_stats(
    fields: np.ndarray,
    paired: np.ndarray,
    fluid: np.ndarray,
    interior: np.ndarray,
    spacing: tuple[float, float, float],
    cells: np.ndarray,
    levels: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Per-sample reductions of (N, 3, z, y, x) `fields` with `paired` (N, 3,
    ...) uDALES snapshots (same conditioning time): level sums (N, 3, z), the
    values at `cells` (N, 3, M), interior mean squares of divergence and
    vorticity, line spectra per direction and band (N, 3, nk; mean over the
    fully fluid lines) and the RMS distance to the paired snapshot."""
    n = len(fields)
    m = fluid[None].astype(np.float64)
    dz, dy, dx = spacing
    out: dict[str, Any] = {
        "lev_sum": np.zeros((n, 3, fluid.shape[0])),
        "lev_sum2": np.zeros((n, 3, fluid.shape[0])),
        "values": np.zeros((n, 3, cells.size), np.float32),
        "div_ms": np.zeros(n),
        "omega_ms": np.zeros(n),
        "dist_paired": np.zeros(n),
        "spec": {},
        "k": {},
        "lines": {},
    }
    for i in range(n):
        f = fields[i].astype(np.float64)
        out["lev_sum"][i] = (f * m).sum(axis=(2, 3))
        out["lev_sum2"][i] = (f * f * m).sum(axis=(2, 3))
        out["values"][i] = fields[i].reshape(3, -1)[:, cells]
        p = physics_sums(paired[i], fields[i], interior, spacing)
        out["div_ms"][i] = p["div_ms_recon"]
        out["omega_ms"][i] = p["omega_ms_recon"]
        out["dist_paired"][i] = rms_distance(fields[i], paired[i], fluid)
        for band, lev in levels.items():
            for axis, d in (("x", dx), ("y", dy)):
                key = f"{axis}_{band}"
                k, e, n_lines = line_spectra(fields[i], fluid, lev, axis, d)
                if key not in out["spec"]:
                    out["spec"][key] = np.zeros((n, 3, k.size))
                    out["k"][key], out["lines"][key] = k, n_lines
                out["spec"][key][i] = e / max(n_lines, 1)
    return out


def group_stats(fields: np.ndarray, real: np.ndarray, fluid: np.ndarray) -> dict:
    """Statistics of one group of T samples (one per selected snapshot) against
    the T uDALES snapshots: Reynolds-stress profiles (6, z) across the group
    and compute_ae.temporal_sums (time mean and resolved TKE)."""
    rs = ge.reynolds_stresses(fields, fluid)["profile"]
    stress = np.stack([rs[i, j] for i, j in ge.STRESS_PAIRS])
    return {"stress": stress, **temporal_sums(real, fields, fluid)}


def draw_stats(draws: np.ndarray, fluid: np.ndarray) -> dict[str, np.ndarray]:
    """(S, T, 3, ...) draws (S seeds for each of T histories): pairwise RMS
    distances between the draws of each history (T, S(S-1)/2) and the
    per-cell unbiased variance over the draws, level mean averaged over the
    histories (3, z)."""
    dist = np.stack(
        [pair_distances(draws[:, t], fluid)[0] for t in range(draws.shape[1])]
    )
    var = np.zeros((3, fluid.shape[0]))
    for t in range(draws.shape[1]):
        var += level_mean(draws[:, t].astype(np.float64).var(axis=0, ddof=1), fluid)
    return {"pair_dist": dist, "var": var / draws.shape[1]}


def pack(values: np.ndarray) -> np.ndarray:
    return np.clip(np.round(values / PACK), -32767, 32767).astype(np.int16)


def unpack(values: np.ndarray) -> np.ndarray:
    return values.astype(np.float64) * PACK


# --- scalars of one trajectory file ---------------------------------------


def profile_from_sums(s: np.ndarray, s2: np.ndarray, count: np.ndarray) -> dict:
    """Mean and fluctuation-RMS profiles (3, z) from per-sample level sums
    (N, 3, z) and fluid cells per level (z,)."""
    n = s.shape[0] * np.maximum(count, 1.0)
    mean = s.sum(axis=0) / n
    rms = np.sqrt(np.maximum(s2.sum(axis=0) / n - mean**2, 0.0))
    return {"mean": mean, "rms": rms}


def weighted_profile_rmse(a: np.ndarray, b: np.ndarray, count: np.ndarray) -> float:
    """RMSE over components and levels of (3, z) profiles, weighted by `count`."""
    w = np.broadcast_to(count, a.shape)
    ok = np.isfinite(a) & np.isfinite(b) & (w > 0)
    return float(np.sqrt(np.sum(w[ok] * (a[ok] - b[ok]) ** 2) / np.sum(w[ok])))


def group_scalars(
    ds: xr.Dataset, sel: np.ndarray, ref: np.ndarray, g: int | None, g_ref: int
) -> dict:
    """Scalars of the samples `sel` (group index `g` for the group variables,
    None: no group statistics) against the samples `ref` (group `g_ref`)."""
    count = ds["level_count"].values
    out: dict[str, float] = {}
    pa = profile_from_sums(ds["lev_sum"].values[sel], ds["lev_sum2"].values[sel], count)
    pb = profile_from_sums(ds["lev_sum"].values[ref], ds["lev_sum2"].values[ref], count)
    out["profile_rmse"] = weighted_profile_rmse(pa["mean"], pb["mean"], count)
    out["rms_profile_rmse"] = weighted_profile_rmse(pa["rms"], pb["rms"], count)
    # W1 from the drawn cells, weighted to all fluid cells of their level.
    va, vb = unpack(ds["values"].values[sel]), unpack(ds["values"].values[ref])
    lev, wt = ds["cell_level"].values, ds["cell_weight"].values
    smean = ds["lev_sum"].values / np.maximum(count, 1.0)  # (N, 3, z)
    w1, w1f = [], []
    for c, name in enumerate(COMPONENTS):
        a, b = va[:, c], vb[:, c]
        wa, wb = np.tile(wt, (len(a), 1)), np.tile(wt, (len(b), 1))
        w1.append(weighted_w1(a, b, wa, wb))
        fa = a - smean[sel][:, c][:, lev]
        fb = b - smean[ref][:, c][:, lev]
        w1f.append(weighted_w1(fa, fb, wa, wb))
        out[f"w1_{name}"] = w1[-1]
    out["w1"] = float(np.mean(w1))
    out["w1_fluct"] = float(np.mean(w1f))
    # Spectra (compute_ae definitions).
    k_small = 2 * np.pi / (8 * float(ds.attrs["dx"]))
    for d in DIRECTIONS:
        for b in BANDS:
            key = f"{d}_{b}"
            if f"spec_{key}" not in ds or float(ds.attrs[f"lines_{key}"]) == 0:
                continue
            k = ds[f"k_{key}"].values
            ea = ds[f"spec_{key}"].values[sel].mean(axis=0).sum(axis=0, keepdims=True)
            eb = ds[f"spec_{key}"].values[ref].mean(axis=0).sum(axis=0, keepdims=True)
            out[f"lsd_{key}_uvw"] = float(log_spectral_distance(ea, eb)[0])
            out[f"eratio_small_{key}_uvw"] = float(
                band_energy_ratio(k, ea, eb, k_small)[0]
            )
            out[f"eratio_{key}_uvw"] = float(band_energy_ratio(k, ea, eb)[0])
    if "lsd_x_above_uvw" in out and "lsd_y_above_uvw" in out:
        out["lsd"] = 0.5 * (out["lsd_x_above_uvw"] + out["lsd_y_above_uvw"])
    # Physics on interior cells.
    div = ds["div_ms"].values
    om = ds["omega_ms"].values
    out["div_rms"] = float(np.sqrt(div[sel].mean()))
    out["div_ratio"] = float(np.sqrt(div[sel].mean() / div[ref].mean()))
    out["enstrophy_ratio"] = float(om[sel].mean() / om[ref].mean())
    out["dist_paired"] = float(ds["dist_paired"].values[sel].mean())
    if g is not None:
        cnt = ds["level_count"].values.sum()
        tke_t = ds["tmp_tke_true"].values[g].sum()
        out["tke_ratio"] = float(ds["tmp_tke_recon"].values[g].sum() / tke_t)
        out["tke_rel_rmse"] = float(
            np.sqrt(
                ds["tmp_tke_sse"].values[g].sum() / ds["tmp_tke_true2"].values[g].sum()
            )
        )
        out["mean_rel_l2"] = float(
            np.sqrt(
                ds["tmp_mean_sse"].values[g].sum() / ds["tmp_mean_sum2"].values[g].sum()
            )
        )
        out["tke_mean"] = float(ds["tmp_tke_recon"].values[g].sum() / cnt)
        sa, sb = ds["stress"].values[g], ds["stress"].values[g_ref]
        out["stress_rmse"] = weighted_profile_rmse(sa, sb, count)
    return out


def trajectory_scalars(
    ds: xr.Dataset, reference_offset: int
) -> dict[str, dict[str, float]]:
    """Per source: scalars against `real` (generated sources: mean over seeds,
    plus `<metric>_seed_std`), the spread metrics of the seeded sources."""
    src = ds["sample_source"].values.astype(str)
    seed = ds["sample_seed"].values
    gsrc = ds["group_source"].values.astype(str)
    gseed = ds["group_seed"].values
    ref = np.flatnonzero(src == "real")
    g_ref = int(np.flatnonzero(gsrc == "real")[0])
    ds_names = list(ds["dsource"].values.astype(str)) if "dsource" in ds else []
    real_pairs = float(ds["real_pair_dist"].values.mean())
    shift = f"real_shift{reference_offset}"
    oi = list(ds["offset"].values).index(reference_offset)
    shift_var = ds["shift_var"].values[oi]
    count = ds["level_count"].values
    out: dict[str, dict[str, float]] = {}
    for s in dict.fromkeys(src):
        per = []
        for sd in sorted(set(seed[src == s])):
            sel = np.flatnonzero((src == s) & (seed == sd))
            gi = np.flatnonzero((gsrc == s) & (gseed == sd))
            per.append(
                group_scalars(ds, sel, ref, int(gi[0]) if gi.size else None, g_ref)
            )
        keys = [k for k in per[0] if all(k in p for p in per)]
        out[s] = {k: float(np.mean([p[k] for p in per])) for k in keys}
        if len(per) > 1:
            out[s] |= {
                f"{k}_seed_std": float(np.std([p[k] for p in per])) for k in keys
            }
        out[s]["dist_ratio"] = out[s]["dist_paired"] / float(
            ds["dist_paired"].values[src == shift].mean()
        )
        if s in ds_names:
            j = ds_names.index(s)
            out[s]["spread"] = float(ds["draw_pair_dist"].values[j].mean()) / real_pairs
            w = np.broadcast_to(count, shift_var.shape)
            out[s]["short_var_ratio"] = float(
                np.sum(w * ds["draw_var"].values[j]) / np.sum(w * shift_var)
            )
    return out


def across(values: list[dict[str, float]]) -> dict[str, dict[str, float]]:
    """mean, population std, min, max across trajectories of every shared key."""
    keys = [k for k in values[0] if all(k in v for v in values)]
    out = {}
    for k in keys:
        x = np.array([v[k] for v in values], dtype=float)
        out[k] = {
            "mean": float(np.nanmean(x)),
            "std": float(np.nanstd(x)),
            "min": float(np.nanmin(x)),
            "max": float(np.nanmax(x)),
        }
    return out


def pooled_curves(dss: list[xr.Dataset], groups: list[tuple[str, int]]) -> xr.Dataset:
    """Curves pooled over trajectories for the figures, per (source, seed)
    group (seed -1: all samples of the source): mean / RMS / stress profiles,
    spectra on the wavenumbers of the smallest domain (mean over trajectories),
    W1 per level and value densities, draw-variance profiles."""
    z = dss[0]["z"].values
    nz = z.size
    k_common = {}
    for key in (f"{d}_{b}" for d in DIRECTIONS for b in BANDS):
        ks = [ds[f"k_{key}"].values for ds in dss if f"k_{key}" in ds]
        k_common[key] = min(ks, key=len)
    names = [f"{s}:{sd}" for s, sd in groups]
    data: dict[str, Any] = {}
    prof = {k: np.full((len(groups), 3, nz), np.nan) for k in ("mean", "rms")}
    stress = np.full((len(groups), len(PAIRS), nz), np.nan)
    spec = {k: np.full((len(groups), 3, len(v)), np.nan) for k, v in k_common.items()}
    for gi, (s, sd) in enumerate(groups):
        s1 = s2 = cnt = 0.0
        st, stw = 0.0, 0.0
        sp: dict[str, list[np.ndarray]] = {k: [] for k in k_common}
        for ds in dss:
            src = ds["sample_source"].values.astype(str)
            seed = ds["sample_seed"].values
            sel = (src == s) & ((seed == sd) | (sd == -1))
            if not sel.any():
                continue
            c = ds["level_count"].values
            s1 = s1 + ds["lev_sum"].values[sel].sum(axis=0)
            s2 = s2 + ds["lev_sum2"].values[sel].sum(axis=0)
            cnt = cnt + sel.sum() * c
            gsrc = ds["group_source"].values.astype(str)
            gseed = ds["group_seed"].values
            gsel = (gsrc == s) & ((gseed == sd) | (sd == -1))
            if gsel.any():
                st = st + ds["stress"].values[gsel].mean(axis=0) * c
                stw = stw + c
            for key, kc in k_common.items():
                if f"spec_{key}" in ds and float(ds.attrs[f"lines_{key}"]) > 0:
                    e = ds[f"spec_{key}"].values[sel].mean(axis=0)
                    sp[key].append(to_common_k(ds[f"k_{key}"].values, e, kc))
        if np.isscalar(cnt):
            continue
        mean = s1 / np.maximum(cnt, 1.0)
        prof["mean"][gi] = mean
        prof["rms"][gi] = np.sqrt(np.maximum(s2 / np.maximum(cnt, 1.0) - mean**2, 0))
        if not np.isscalar(stw):
            stress[gi] = st / np.maximum(stw, 1.0)
        for key in k_common:
            if sp[key]:
                spec[key][gi] = np.nanmean(np.stack(sp[key]), axis=0)
    data["mean"] = (("group", "component", "z"), prof["mean"])
    data["rms"] = (("group", "component", "z"), prof["rms"])
    data["stress"] = (("group", "pair", "z"), stress)
    coords: dict[str, Any] = {
        "group": names,
        "component": list(COMPONENTS),
        "pair": list(PAIRS),
        "z": z,
    }
    for key, kc in k_common.items():
        coords[f"k_{key}"] = kc
        data[f"spec_{key}"] = (("group", "component", f"k_{key}"), spec[key])
    return xr.Dataset(data, coords=coords)


def trajectory_profiles(
    dss: list[xr.Dataset], groups: list[tuple[str, int]]
) -> xr.Dataset:
    """Per trajectory and (source, seed) group (seed -1: all samples): mean
    and fluctuation-RMS profiles (3, z) over that trajectory's samples, divided
    by its mean inflow speed, and the Reynolds-stress profiles (6, z) divided
    by its square. Unlike pooled_curves, no between-trajectory variance enters."""
    nz = dss[0]["z"].size
    mean = np.full((len(dss), len(groups), 3, nz), np.nan)
    rms = np.full_like(mean, np.nan)
    stress = np.full((len(dss), len(groups), len(PAIRS), nz), np.nan)
    for i, ds in enumerate(dss):
        u_in = float(ds.attrs["inflow_speed_mean"])
        src = ds["sample_source"].values.astype(str)
        seed = ds["sample_seed"].values
        gsrc = ds["group_source"].values.astype(str)
        gseed = ds["group_seed"].values
        for j, (s, sd) in enumerate(groups):
            sel = (src == s) & ((seed == sd) | (sd == -1))
            if not sel.any():
                continue
            p = profile_from_sums(
                ds["lev_sum"].values[sel],
                ds["lev_sum2"].values[sel],
                ds["level_count"].values,
            )
            mean[i, j], rms[i, j] = p["mean"] / u_in, p["rms"] / u_in
            gsel = (gsrc == s) & ((gseed == sd) | (sd == -1))
            if gsel.any():
                stress[i, j] = ds["stress"].values[gsel].mean(axis=0) / u_in**2
    dims = ("traj", "group")
    return xr.Dataset(
        {
            "traj_mean": (dims + ("component", "z"), mean),
            "traj_rms": (dims + ("component", "z"), rms),
            "traj_stress": (dims + ("pair", "z"), stress),
            "traj_inflow_speed": (
                "traj",
                [float(ds.attrs["inflow_speed_mean"]) for ds in dss],
            ),
        },
        coords={
            "traj": [int(ds.attrs["traj"]) for ds in dss],
            "group": [f"{s}:{sd}" for s, sd in groups],
            "component": list(COMPONENTS),
            "pair": list(PAIRS),
            "z": dss[0]["z"].values,
        },
    )


def pooled_values(dss: list[xr.Dataset], sources: list[str], n_bins: int) -> xr.Dataset:
    """Weighted value densities (fluid-cell weights) per source and component,
    on bins over the 0.05-99.95 % range of uDALES, and W1 per level (3, z)."""
    nz = dss[0]["z"].size
    vals: dict[str, list] = {s: [] for s in sources}
    for ds in dss:
        src = ds["sample_source"].values.astype(str)
        v = unpack(ds["values"].values)
        for s in sources:
            sel = src == s
            if sel.any():
                vals[s].append(
                    (v[sel], ds["cell_level"].values, ds["cell_weight"].values)
                )
    edges = np.zeros((3, n_bins + 1))
    dens = np.full((len(sources), 3, n_bins), np.nan)
    w1_level = np.full((len(sources), 3, nz), np.nan)
    for c in range(3):
        rv = np.concatenate([x[:, c].ravel() for x, _, _ in vals["real"]])
        lo, hi = np.percentile(rv, [0.05, 99.95])
        edges[c] = np.linspace(lo, hi, n_bins + 1)
    for i, s in enumerate(sources):
        if not vals[s]:
            continue
        for c in range(3):
            x = np.concatenate([v[:, c].ravel() for v, _, _ in vals[s]])
            w = np.concatenate([np.tile(wt, len(v)) for v, _, wt in vals[s]])
            dens[i, c], _ = np.histogram(x, edges[c], weights=w, density=True)
            for z in range(nz):
                a = np.concatenate(
                    [v[:, c][:, lv == z].ravel() for v, lv, _ in vals[s]]
                )
                b = np.concatenate(
                    [v[:, c][:, lv == z].ravel() for v, lv, _ in vals["real"]]
                )
                w1_level[i, c, z] = weighted_w1(a, b)
    centres = 0.5 * (edges[:, 1:] + edges[:, :-1])
    return xr.Dataset(
        {
            "density": (("vsource", "component", "bin"), dens),
            "bin_centre": (("component", "bin"), centres),
            "w1_level": (("vsource", "component", "z"), w1_level),
        },
        coords={
            "vsource": sources,
            "component": list(COMPONENTS),
            "z": dss[0]["z"].values,
        },
    )


class TrajectoryAccumulator:
    """Reductions of every source of one trajectory, added one source at a
    time (so whole fields never pile up), assembled into the per-trajectory
    Dataset of compute_fm (pure numpy, tested without the model)."""

    def __init__(
        self,
        real: np.ndarray,
        fluid: np.ndarray,
        spacing: tuple[float, float, float],
        z: np.ndarray,
        cells: np.ndarray,
        cell_level: np.ndarray,
        cell_weight: np.ndarray,
        times: Sequence[int],
    ) -> None:
        self.real, self.fluid, self.spacing, self.z = real, fluid, spacing, z
        self.cells, self.cell_level, self.cell_weight = cells, cell_level, cell_weight
        self.times = list(times)
        self.interior = sm.interior_cells(fluid)
        open_levels = np.flatnonzero(fluid.all(axis=(1, 2)))
        self.k_c = int(open_levels[0]) if open_levels.size else fluid.shape[0]
        self.levels = {
            "canopy": np.arange(0, self.k_c),
            "above": np.arange(self.k_c, fluid.shape[0]),
        }
        self.parts: list[dict] = []
        self.meta: list[tuple[str, int, int]] = []  # (source, seed, time) per sample
        self.groups: list[tuple[str, int, dict]] = []
        self.draws: dict[str, dict] = {}
        self.offsets: list[int] = []
        self.shift_var: list[np.ndarray] = []
        self.shift_dist: list[list[float]] = []
        self.add("real", -1, real, self.times)
        self.real_pd, self.real_lag = pair_distances(real, fluid)

    def add(
        self, source: str, seed: int, fields: np.ndarray, ts: Sequence[int]
    ) -> None:
        """Samples (one per selected snapshot) of one source and seed."""
        self.parts.append(
            sample_stats(
                fields,
                self.real,
                self.fluid,
                self.interior,
                self.spacing,
                self.cells,
                self.levels,
            )
        )
        self.meta.extend((source, seed, int(t)) for t in ts)
        if len(fields) == len(self.times):
            self.groups.append(
                (source, seed, group_stats(fields, self.real, self.fluid))
            )

    def add_shift(self, offset: int, shifted: np.ndarray, ts: Sequence[int]) -> None:
        """The uDALES snapshots `offset` saved steps later (source real_shift<k>)."""
        self.add(f"real_shift{offset}", -1, shifted, ts)
        self.offsets.append(offset)
        diff = shifted.astype(np.float64) - self.real
        self.shift_var.append(level_mean(0.5 * diff**2, self.fluid).mean(axis=0))
        self.shift_dist.append(
            [rms_distance(a, b, self.fluid) for a, b in zip(shifted, self.real)]
        )

    def add_draws(self, source: str, draws: np.ndarray) -> None:
        """(S, T, 3, ...) draws of a seeded source (seed s = draws[s])."""
        for s in range(len(draws)):
            self.add(source, s, draws[s], self.times)
        self.draws[source] = draw_stats(draws, self.fluid)

    def dataset(self, attrs: dict, latents: dict | None = None) -> xr.Dataset:
        parts, meta, groups = self.parts, self.meta, self.groups
        cat = lambda key: np.concatenate([p[key] for p in parts])  # noqa: E731
        dsn: dict[str, Any] = {
            "lev_sum": (("sample", "component", "z"), cat("lev_sum")),
            "lev_sum2": (("sample", "component", "z"), cat("lev_sum2")),
            "values": (("sample", "component", "cell"), pack(cat("values"))),
            "div_ms": ("sample", cat("div_ms")),
            "omega_ms": ("sample", cat("omega_ms")),
            "dist_paired": ("sample", cat("dist_paired")),
            "sample_source": ("sample", np.array([m[0] for m in meta])),
            "sample_seed": ("sample", np.array([m[1] for m in meta])),
            "sample_time": ("sample", np.array([m[2] for m in meta])),
            "cell_level": ("cell", self.cell_level),
            "cell_weight": ("cell", self.cell_weight),
            "level_count": ("z", self.fluid.sum(axis=(1, 2)).astype(float)),
            "group_source": ("group", np.array([g[0] for g in groups])),
            "group_seed": ("group", np.array([g[1] for g in groups])),
            "stress": (
                ("group", "pair", "z"),
                np.stack([g[2]["stress"] for g in groups]),
            ),
            "real_pair_dist": ("rpair", self.real_pd),
            "real_pair_lag": ("rpair", self.real_lag),
            "shift_var": (("offset", "component", "z"), np.stack(self.shift_var)),
            "shift_dist": (("offset", "snapshot"), np.asarray(self.shift_dist)),
            "draw_pair_dist": (
                ("dsource", "snapshot", "dpair"),
                np.stack([v["pair_dist"] for v in self.draws.values()]),
            ),
            "draw_var": (
                ("dsource", "component", "z"),
                np.stack([v["var"] for v in self.draws.values()]),
            ),
        }
        for name, m in (latents or {}).items():
            dsn[f"lat_{name}_n"] = ((), float(m["n"]))
            dsn[f"lat_{name}_sum"] = ("latent_channel", m["sum"])
            dsn[f"lat_{name}_sum2"] = ("latent_channel", np.diag(m["outer"]).copy())
        for key in ("mean_sse", "mean_sum2", "var_true", "var_recon"):
            dsn[f"tmp_{key}"] = (
                ("group", "component", "z"),
                np.stack([g[2][key] for g in groups]),
            )
        for key in ("tke_true", "tke_recon", "tke_sse", "tke_true2"):
            dsn[f"tmp_{key}"] = (("group", "z"), np.stack([g[2][key] for g in groups]))
        coords: dict[str, Any] = {
            "component": list(COMPONENTS),
            "z": self.z,
            "pair": list(PAIRS),
            "offset": self.offsets,
            "dsource": list(self.draws),
        }
        out_attrs: dict[str, Any] = {}
        for key in parts[0]["spec"]:
            coords[f"k_{key}"] = parts[0]["k"][key]
            dsn[f"spec_{key}"] = (
                ("sample", "component", f"k_{key}"),
                np.concatenate([p["spec"][key] for p in parts]),
            )
            out_attrs[f"lines_{key}"] = parts[0]["lines"][key]
        dz, dy, dx = self.spacing
        out_attrs |= {
            "grid": list(self.fluid.shape),
            "dz": dz,
            "dy": dy,
            "dx": dx,
            "k_c": self.k_c,
            "fluid_cells": int(self.fluid.sum()),
            "time_indices": self.times,
        }
        return xr.Dataset(dsn, coords=coords, attrs=out_attrs | attrs)


# ---------------------------------------------------------------------------
# Model evaluation
# ---------------------------------------------------------------------------


def _encode_decode(
    model: Any, real: np.ndarray, data: Any, traj: int, dev: Any
) -> tuple:
    """AE reconstructions (N, 3, ...) and the token moments of the normalised
    real latents (generator_evaluation.latent_moments, merged)."""
    import torch
    from eval_common import expand

    recon, parts = [], []
    with torch.no_grad():
        for i in range(len(real)):
            state = torch.from_numpy(real[i : i + 1]).to(dev)
            enc = model.encode_latents(
                state,
                expand(data.geometry_for(traj), 1, dev),
                expand(data.geom_features_for(traj), 1, dev),
            )
            parts.append(ge.latent_moments(enc.z.float().cpu().numpy()))
            recon.append(model.decode_latents(enc.z, enc).float().cpu().numpy())
            del state, enc
    torch.cuda.empty_cache()
    return np.concatenate(recon), ge.merge_latent_moments(parts)


def _tallest(fluid: np.ndarray) -> tuple[int, int]:
    """(y, x) of the column with the most solid cells."""
    solid = (~fluid).sum(axis=0)
    return tuple(int(i) for i in np.unravel_index(np.argmax(solid), solid.shape))  # type: ignore[return-value]


def slices_dataset(
    attrs: dict,
    z: np.ndarray,
    y: np.ndarray,
    x: np.ndarray,
    heights: Sequence[float],
    fluid: np.ndarray,
    real: np.ndarray,
    ae: np.ndarray,
    draws: np.ndarray,
    window: np.ndarray | None,
    n_keep: int,
) -> xr.Dataset:
    """Planes of one snapshot: horizontal levels nearest to `heights` and the
    x-z plane through the tallest building, of uDALES / AE (3, z, y, x),
    `n_keep` draws (S, 3, ...), per-cell std of |u| over all S draws and over
    the real `window` (T, 3, ...) snapshots."""
    lv = sorted({int(np.argmin(np.abs(z - h))) for h in heights})
    yb, xb = _tallest(fluid)

    def spd(f: np.ndarray) -> np.ndarray:
        return np.sqrt((f.astype(np.float64) ** 2).sum(axis=-4))

    hd, vd = ("height", "y", "x"), ("z", "x")
    data: dict[str, Any] = {
        "fluid_h": (hd, fluid[lv].astype(np.int8)),
        "fluid_xz": (vd, fluid[:, yb].astype(np.int8)),
        "real_h": (("component",) + hd, real[:, lv]),
        "ae_h": (("component",) + hd, ae[:, lv]),
        "gen_h": (("draw", "component") + hd, draws[:n_keep][:, :, lv]),
        "real_xz": (("component",) + vd, real[:, :, yb]),
        "ae_xz": (("component",) + vd, ae[:, :, yb]),
        "gen_xz": (("draw", "component") + vd, draws[:n_keep][:, :, :, yb]),
        "draw_std_speed_h": (hd, spd(draws).std(axis=0, ddof=1)[lv]),
    }
    if window is not None:
        data["real_time_std_speed_h"] = (hd, spd(window).std(axis=0, ddof=1)[lv])
    return xr.Dataset(
        data,
        coords={"height": z[lv], "z": z, "y": y, "x": x, "component": list(COMPONENTS)},
        attrs=attrs
        | {
            "num_draws": len(draws),
            "window_snapshots": 0 if window is None else len(window),
            "y_tallest_m": float(y[yb]),
            "x_tallest_m": float(x[xb]),
        },
    )


def write_slices(ds: xr.Dataset, path: pathlib.Path) -> None:
    enc = {
        v: {"zlib": True, "complevel": 4}
        | (
            {"dtype": "int16", "scale_factor": PACK, "_FillValue": -32768}
            if ds[v].dtype.kind == "f"
            else {}
        )
        for v in ds.data_vars
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.nc")
    ds.to_netcdf(tmp, encoding=enc)
    os.replace(tmp, path)


class Runner:
    """Model, data and the shared conditioning (selection, shuffled histories)."""

    def __init__(self, cfg: DictConfig) -> None:
        import torch
        from eval_common import device, load_latent_generator, open_dataset

        self.cfg, self.gc = cfg, cfg.generator
        self.dev = device(cfg.device)
        self.torch = torch
        torch.set_num_threads(8)
        self.model, self.train_cfg = load_latent_generator(
            REPO / self.gc.model_dir, torch.device("cpu")
        )
        set_decode_mode(self.model, self.gc.get("decode_spatial_mode"))
        self.data = open_dataset(self.train_cfg, str(REPO / cfg.data_dir), cfg.split)
        self.steps = int(
            self.gc.num_steps or self.train_cfg.generator.sampling.num_steps
        )
        self.sampler = str(self.gc.sampler)
        self.lock = None if self.gc.gpu_lock is None else str(REPO / self.gc.gpu_lock)
        n = len(self.data._state_files)
        if self.gc.max_trajectories is not None:
            n = min(n, int(self.gc.max_trajectories))
        self.trajs = list(range(n))
        k = int(self.gc.snapshots_per_trajectory)
        self.selection = {
            t: select_times(int(self.data._traj_lengths[t]), k) for t in self.trajs
        }
        order = [(t, s) for t in self.trajs for s in self.selection[t]]
        hist = torch.stack([self.data.params_hist_for(t, s) for t, s in order])
        rng = np.random.default_rng(int(cfg.seed))
        perm = np.roll(rng.permutation(len(order)), 1)
        self.order, self.hist = order, hist
        self.shuffled = hist[torch.as_tensor(perm)]
        self.mean_hist = (
            self.model.param_mean.detach()
            .float()
            .cpu()
            .reshape(1, 1, -1)
            .expand_as(hist)
        )

    def on_gpu(self) -> Any:
        """Context: the GPU lock held and the model on the GPU."""
        import contextlib

        @contextlib.contextmanager
        def ctx() -> Any:
            with gpu_lock(self.lock):
                self.model.to(self.dev)
                try:
                    yield
                finally:
                    self.model.to("cpu")
                    self.torch.cuda.empty_cache()

        return ctx()

    def generate(
        self,
        hist: Any,
        traj: int,
        seed: int,
        steps: int | None = None,
        sampler: str | None = None,
        latents: list | None = None,
        data: Any = None,
    ) -> np.ndarray:
        from eval_common import generator_samples

        return generator_samples(
            self.model,
            hist,
            data or self.data,
            traj,
            seed,
            steps or self.steps,
            int(self.gc.batch_size),
            self.dev,
            sampler=sampler or self.sampler,
            latents=latents,
        )

    def histories(self, traj: int) -> dict[str, Any]:
        idx = [i for i, (t, _) in enumerate(self.order) if t == traj]
        h = self.hist[idx]
        return {
            "generated": h,
            "const_history": h[:, -1:].expand_as(h).contiguous(),
            "shuffled_history": self.shuffled[idx],
            "mean_inflow": self.mean_hist[idx],
        }


def evaluate_trajectory(
    r: Runner, traj: int, out: pathlib.Path, bulk: pathlib.Path
) -> None:
    from eval_common import grid_spacing, load_states

    gc, data = r.gc, r.data
    times = r.selection[traj]
    n_t = int(data._traj_lengths[traj])
    fluid = data.geometry_for(traj).numpy().astype(bool)
    spacing = grid_spacing(data, traj)
    sfile = data._state_files[traj]
    with xr.open_dataset(sfile) as sds:
        z, y, x = (sds[c].values.astype(float) for c in ("zt", "yt", "xt"))
        geometry = str(sds.attrs.get("geometry_stl", "?")).removesuffix(".stl")
        spinup = float(sds.attrs.get("spinup_time_s", np.nan))
    rng = np.random.default_rng([int(r.cfg.seed), traj])
    cells, cell_level, cell_weight = level_cells(fluid, int(gc.values_per_level), rng)
    hists = r.histories(traj)
    seed0 = 1000 * int(r.cfg.seed)
    n_seeds = int(gc.num_noise_seeds)
    t0 = time.perf_counter()

    real = load_states(data, traj, times)
    acc = TrajectoryAccumulator(
        real, fluid, spacing, z, cells, cell_level, cell_weight, times
    )
    for o in [int(o) for o in gc.reference_offsets]:
        st = shifted_times(times, o, n_t)
        acc.add_shift(o, load_states(data, traj, st), st)
    with r.on_gpu():
        ae, lat_real = _encode_decode(r.model, real, data, traj, r.dev)
    acc.add("ae_recon", -1, ae, times)
    del ae
    lat_gen: list = []
    for source, h in hists.items():
        with r.on_gpu():
            d = np.stack(
                [
                    r.generate(
                        h,
                        traj,
                        seed0 + s,
                        latents=lat_gen if source == "generated" else None,
                    )
                    for s in range(n_seeds)
                ]
            )
        acc.add_draws(source, d)
        if source == "generated":
            sweep_base = d[0].copy()
        del d
        print(
            f"  traj {traj}: {source} done, {time.perf_counter() - t0:.0f} s",
            flush=True,
        )
    for how, ks in gc.sweep.items():
        for k in ks:
            if how == r.sampler and int(k) == r.steps:
                f = sweep_base
            else:
                with r.on_gpu():
                    f = r.generate(hists["generated"], traj, seed0, int(k), str(how))
            acc.add(f"{how}{int(k)}", 0, f, times)
            del f
    del sweep_base
    print(f"  traj {traj}: sweep done, {time.perf_counter() - t0:.0f} s", flush=True)

    # Latent moments: per-channel sums in the results, full moments in bulk.
    lat_g = ge.merge_latent_moments(lat_gen)
    np.savez(
        bulk / f"latent_traj_{traj:02d}.npz",
        **{f"real_{k}": v for k, v in lat_real.items()},
        **{f"gen_{k}": v for k, v in lat_g.items()},
    )
    pfile = sfile.parent.parent.parent / "param" / r.cfg.split / sfile.name
    with xr.open_dataset(pfile) as pds:
        inflow = pds["velocity_magnitude"].values[times]
        angle = pds["inflow_angle"].values[times]
    ds = acc.dataset(
        {
            "traj": traj,
            "geometry": geometry,
            "sample": sfile.stem,
            "inflow_speed_mean": float(np.mean(inflow)),
            "inflow_angle_mean": float(np.mean(angle)),
            "spinup_time_s": spinup,
            "num_steps": r.steps,
            "sampler": r.sampler,
            "num_noise_seeds": n_seeds,
        },
        latents={"real": lat_real, "gen": lat_g},
    )
    path = out / "traj" / f"traj_{traj:02d}.nc"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.nc")
    ds.to_netcdf(tmp, encoding={"values": {"zlib": True, "complevel": 4}})
    os.replace(tmp, path)
    del acc

    # Figure snapshot: planes of uDALES, AE and draws, and the real window.
    t_fig = int(r.cfg.figures.time_index)
    half = int(gc.diversity_window)
    wt = list(range(max(0, t_fig - half), min(n_t, t_fig + half + 1)))
    window = load_states(data, traj, wt)
    truth = window[wt.index(t_fig)][None]
    hist_fig = data.params_hist_for(traj, t_fig)[None]
    with r.on_gpu():
        ae_fig, _ = _encode_decode(r.model, truth, data, traj, r.dev)
        draws = np.concatenate(
            [
                r.generate(hist_fig, traj, 5000 * (int(r.cfg.seed) + 1) + s)
                for s in range(int(gc.figure_draws))
            ]
        )
    with xr.open_dataset(sfile) as sds:
        time_s = float(sds["time"].values[t_fig])
    write_slices(
        slices_dataset(
            {
                "setup": "realistic",
                "traj": traj,
                "geometry": geometry,
                "time_index": t_fig,
                "time_s": time_s,
                "inflow_angle_deg": float(hist_fig[0, -1, 0]),
                "inflow_speed": float(hist_fig[0, -1, 1]),
                "dx": spacing[2],
                "dy": spacing[1],
                "dz": spacing[0],
            },
            z,
            y,
            x,
            list(gc.slice_heights_m),
            fluid,
            truth[0],
            ae_fig[0],
            draws,
            window,
            int(gc.figure_draws_kept),
        ),
        out / "slices" / f"realistic_traj_{traj:02d}.nc",
    )
    print(
        f"trajectory {traj} ({geometry}) done in {time.perf_counter() - t0:.0f} s",
        flush=True,
    )


def barcelona_slices(r: Runner, out: pathlib.Path) -> None:
    """Planes of the Barcelona snapshot of the combined field figure (zero-shot)."""
    from eval_common import grid_spacing, load_states, open_dataset

    bc = r.gc.barcelona
    traj, t_fig = int(bc.trajectory), int(bc.time_index)
    path = out / "slices" / f"barcelona_traj_{traj:02d}.nc"
    if path.exists():
        return
    data = open_dataset(r.train_cfg, str(REPO / bc.data_dir), r.cfg.split)
    fluid = data.geometry_for(traj).numpy().astype(bool)
    truth = load_states(data, traj, [t_fig])
    hist = data.params_hist_for(traj, t_fig)[None]
    with r.on_gpu():
        ae, _ = _encode_decode(r.model, truth, data, traj, r.dev)
        draws = np.concatenate(
            [
                r.generate(hist, traj, 5000 * (int(r.cfg.seed) + 1) + s, data=data)
                for s in range(int(bc.draws))
            ]
        )
    sfile = data._state_files[traj]
    with xr.open_dataset(sfile) as sds:
        z, y, x = (sds[c].values.astype(float) for c in ("zt", "yt", "xt"))
        time_s = float(sds["time"].values[t_fig])
    dz, dy, dx = grid_spacing(data, traj)
    write_slices(
        slices_dataset(
            {
                "setup": "barcelona",
                "traj": traj,
                "geometry": "barcelona",
                "time_index": t_fig,
                "time_s": time_s,
                "inflow_angle_deg": float(hist[0, -1, 0]),
                "inflow_speed": float(hist[0, -1, 1]),
                "dx": dx,
                "dy": dy,
                "dz": dz,
                "zero_shot": 1,
            },
            z,
            y,
            x,
            list(r.gc.slice_heights_m),
            fluid,
            truth[0],
            ae[0],
            draws,
            None,
            int(bc.draws),
        ),
        path,
    )
    print(
        f"Barcelona trajectory {traj} snapshot {t_fig}: {len(draws)} zero-shot draws",
        flush=True,
    )


def timing(r: Runner, out: pathlib.Path) -> None:
    """Seconds per sample (batch 1) and peak GPU memory per sampler / steps."""
    from eval_common import load_states

    torch = r.torch
    tm = r.gc.timing
    sizes = [int(np.prod(r.data.geometry_for(t).shape)) for t in r.trajs]
    traj = r.trajs[int(np.argmax(sizes))]
    h = r.data.params_hist_for(traj, r.selection[traj][0])[None]
    rows = []

    def clock(fn: Any) -> tuple[float, float]:
        runs = []
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        for i in range(int(tm.warmup) + int(tm.repeats)):
            torch.cuda.synchronize()
            begin = time.perf_counter()
            fn(i)
            torch.cuda.synchronize()
            if i >= int(tm.warmup):
                runs.append(time.perf_counter() - begin)
        return (
            float(np.median(runs)),
            float(torch.cuda.max_memory_allocated() - base) / 2**30,
        )

    from eval_common import generator_samples

    with r.on_gpu():
        weights = torch.cuda.memory_allocated() / 2**30
        for how, ks in r.gc.sweep.items():
            for k in ks:
                sec, mem = clock(
                    lambda i: generator_samples(
                        r.model, h, r.data, traj, i, int(k), 1, r.dev, sampler=str(how)
                    )
                )
                rows.append(
                    {
                        "sampler": str(how),
                        "num_steps": int(k),
                        "nfe": int(k) * (2 if how == "heun" else 1),
                        "seconds_per_sample": sec,
                        "peak_gib": mem,
                    }
                )
                print(rows[-1], flush=True)
        real = load_states(r.data, traj, [0])
        from eval_common import ae_reconstruct

        ae_sec, ae_mem = clock(
            lambda i: ae_reconstruct(r.model, real, r.data, traj, 1, r.dev)
        )
        name = torch.cuda.get_device_name(r.dev)
    write_json(
        {
            "rows": rows,
            "ae_seconds": ae_sec,
            "ae_peak_gib": ae_mem,
            "weights_gib": weights,
            "device": name,
            "grid": list(r.data.geometry_for(traj).shape),
            "traj": traj,
            "batch_size": 1,
            "repeats": int(tm.repeats),
            "note": "seconds: median wall clock per sample incl. decoding; peak_gib: peak "
            "allocated GPU memory above the resident weights",
        },
        out / "timing.json",
    )


def summarize(cfg: DictConfig, out: pathlib.Path, bulk: pathlib.Path) -> dict:
    gc = cfg.generator
    files = sorted((out / "traj").glob("traj_*.nc"))
    dss = [xr.load_dataset(f) for f in files]
    seen = seen_in_training(REPO / cfg.data_dir)
    off = int(gc.reference_offset)
    per = []
    for ds in dss:
        sc = trajectory_scalars(ds, off)
        per.append(
            {
                "traj": int(ds.attrs["traj"]),
                "geometry": str(ds.attrs["geometry"]),
                "seen_in_training": str(ds.attrs["geometry"]) in seen,
                "grid": [int(g) for g in np.atleast_1d(ds.attrs["grid"])],
                "inflow_speed_mean": float(ds.attrs["inflow_speed_mean"]),
                "inflow_angle_mean": float(ds.attrs["inflow_angle_mean"]),
                "spinup_time_s": float(ds.attrs["spinup_time_s"]),
                "real_div_rms": float(
                    np.sqrt(
                        ds["div_ms"]
                        .values[ds["sample_source"].values.astype(str) == "real"]
                        .mean()
                    )
                ),
                "real_tke_mean": sc["real"].get("tke_mean", float("nan")),
                "scalars": sc,
            }
        )
    sources = list(per[0]["scalars"])
    groups_of = {
        "all": per,
        "seen": [p for p in per if p["seen_in_training"]],
        "unseen": [p for p in per if not p["seen_in_training"]],
    }
    acr = {
        g: {s: across([p["scalars"][s] for p in ps]) for s in sources}
        for g, ps in groups_of.items()
        if ps
    }
    # Latent spectrum and per-channel moments, pooled over trajectories.
    lat = {"real": [], "gen": []}
    for f in sorted(bulk.glob("latent_traj_*.npz")):
        z = np.load(f)
        for k in lat:
            lat[k].append({m: z[f"{k}_{m}"] for m in ("n", "sum", "outer")})
    lr, lg = ge.merge_latent_moments(lat["real"]), ge.merge_latent_moments(lat["gen"])
    spectrum = ge.latent_spectrum(lr, lg)
    # Pooled curves.
    seeded = [(s, sd) for s in SEEDED for sd in range(int(gc.num_noise_seeds))]
    groups = [
        ("real", -1),
        ("ae_recon", -1),
        (f"real_shift{off}", -1),
        *[(s, -1) for s in SEEDED],
        *seeded,
    ]
    curves = pooled_curves(dss, groups)
    vsrc = ["real", "ae_recon", f"real_shift{off}", *SEEDED]
    values = pooled_values(dss, vsrc, int(gc.n_bins))
    count = sum(ds["level_count"].values for ds in dss)
    extra: dict[str, Any] = {
        "draw_var": (
            ("dsource", "component", "z"),
            sum(ds["draw_var"].values * ds["level_count"].values for ds in dss) / count,
        ),
        "shift_var": (
            ("offset", "component", "z"),
            sum(ds["shift_var"].values * ds["level_count"].values for ds in dss)
            / count,
        ),
        "draw_pair_dist": (
            ("dsource", "dpair_all"),
            np.concatenate(
                [
                    ds["draw_pair_dist"].values.reshape(len(ds["dsource"]), -1)
                    for ds in dss
                ],
                axis=1,
            ),
        ),
        "shift_dist": (
            ("offset", "sdist_all"),
            np.concatenate([ds["shift_dist"].values for ds in dss], axis=1),
        ),
        "real_pair_dist": (
            "rpair_all",
            np.concatenate([ds["real_pair_dist"].values for ds in dss]),
        ),
        "real_pair_lag": (
            "rpair_all",
            np.concatenate([ds["real_pair_lag"].values for ds in dss]),
        ),
        "gen_dist_paired": (
            "gdist_all",
            np.concatenate(
                [
                    ds["dist_paired"].values[
                        ds["sample_source"].values.astype(str) == "generated"
                    ]
                    for ds in dss
                ]
            ),
        ),
        "lat_real_mean": ("latent_channel", lr["sum"] / lr["n"]),
        "lat_real_std": (
            "latent_channel",
            np.sqrt(np.diag(lr["outer"]) / lr["n"] - (lr["sum"] / lr["n"]) ** 2),
        ),
        "lat_gen_mean": ("latent_channel", lg["sum"] / lg["n"]),
        "lat_gen_std": (
            "latent_channel",
            np.sqrt(np.diag(lg["outer"]) / lg["n"] - (lg["sum"] / lg["n"]) ** 2),
        ),
        "lat_eig_real": ("pc", spectrum["real"]),
        "lat_var_gen": ("pc", spectrum["generated"]),
    }
    pooled = xr.merge(
        [
            curves,
            values,
            trajectory_profiles(dss, groups),
            xr.Dataset(
                extra,
                coords={
                    "dsource": list(dss[0]["dsource"].values.astype(str)),
                    "offset": dss[0]["offset"].values,
                },
            ),
        ]
    )
    pooled.attrs["num_trajectories"] = len(dss)
    pooled.to_netcdf(out / "pooled.nc")
    timing_path = out / "timing.json"
    summary = {
        "trajectories": per,
        "across": acr,
        "num_trajectories": {g: len(ps) for g, ps in groups_of.items()},
        "latent_spectrum_bands": spectrum["bands"],
        "latent_tokens": {"real": float(lr["n"]), "generated": float(lg["n"])},
        "timing": json.loads(timing_path.read_text()) if timing_path.exists() else None,
        "settings": {
            "model_dir": str(gc.model_dir),
            "snapshots_per_trajectory": int(gc.snapshots_per_trajectory),
            "num_noise_seeds": int(gc.num_noise_seeds),
            "num_steps": int(dss[0].attrs["num_steps"]),
            "sampler": str(dss[0].attrs["sampler"]),
            "reference_offset": off,
            "reference_offsets": [int(o) for o in gc.reference_offsets],
            "snapshot_dt_s": 5.0,
            "values_per_level": int(gc.values_per_level),
            "sweep": {str(k): [int(x) for x in v] for k, v in gc.sweep.items()},
            "figure_time_index": int(cfg.figures.time_index),
        },
        "spinup_time_s": {
            "mean": float(np.mean([p["spinup_time_s"] for p in per])),
            "min": float(np.min([p["spinup_time_s"] for p in per])),
            "max": float(np.max([p["spinup_time_s"] for p in per])),
        },
        "definitions": __doc__.split("Definitions")[1],
    }
    write_json(summary, out / "summary.json")
    if (REPO / gc.model_dir / "metrics.csv").exists():
        write_json(training_info(cfg), out / "training.json")
    return summary


def training_info(cfg: DictConfig) -> dict:
    """The generator's training curve and parameter counts (CPU)."""
    import csv

    import torch
    from eval_common import load_latent_generator

    model_dir = REPO / cfg.generator.model_dir
    with open(model_dir / "metrics.csv") as f:
        rows = list(csv.DictReader(f))
    model, tc = load_latent_generator(model_dir, torch.device("cpu"))
    count = lambda m: int(sum(p.numel() for p in m.parameters()))  # noqa: E731
    total, ae = count(model), count(model.ae)
    return {
        "epoch": [int(r["epoch"]) for r in rows],
        "train_loss": [float(r["train_loss"]) for r in rows],
        "val_loss": [float(r["val_loss"]) for r in rows],
        "lr": [float(r["lr"]) for r in rows],
        "seconds": [float(r["seconds"]) for r in rows],
        "best_val": json.loads((model_dir / "best_val.json").read_text())["best_val"],
        "parameters_total": total,
        "parameters_ae": ae,
        "parameters_generator": total - ae,
        "batch_size": int(tc.batch_sampler.batch_size),
        "lr_max": float(tc.optimizer.lr),
        "max_epochs": int(tc.trainer.num_epochs),
        "hidden_size": int(tc.architecture.hidden_size),
        "n_layers": int(tc.architecture.n_layers),
        "num_heads": int(tc.architecture.num_heads),
        "param_history_steps": int(tc.architecture.param_history_steps),
    }


def run(cfg: DictConfig) -> dict | None:
    gc = cfg.generator
    out = REPO / cfg.results_dir / "fm"
    bulk = pathlib.Path(gc.bulk_dir)
    out.mkdir(parents=True, exist_ok=True)
    bulk.mkdir(parents=True, exist_ok=True)
    stages = list(gc.stages)
    gpu_stages = {"trajectories", "barcelona", "timing"}
    r = Runner(cfg) if gpu_stages & set(stages) else None
    if "trajectories" in stages:
        assert r is not None
        for traj in r.trajs:
            if (out / "traj" / f"traj_{traj:02d}.nc").exists():
                continue
            evaluate_trajectory(r, traj, out, bulk)
    if "barcelona" in stages:
        assert r is not None
        barcelona_slices(r, out)
    if "timing" in stages:
        assert r is not None
        timing(r, out)
    if "summarize" in stages:
        s = summarize(cfg, out, bulk)
        a = s["across"]["all"]
        for src in (
            "real_shift" + str(int(gc.reference_offset)),
            "ae_recon",
            "generated",
            *ABLATIONS,
        ):
            m = a[src]
            print(
                f"{src:>18}: mean {m['profile_rmse']['mean']:.3f} rms {m['rms_profile_rmse']['mean']:.3f} "
                f"W1 {m['w1']['mean']:.3f} LSD {m['lsd']['mean']:.2f} div {m['div_ratio']['mean']:.2f}"
                + (f" spread {m['spread']['mean']:.2f}" if "spread" in m else ""),
                flush=True,
            )
        return s
    return None


@hydra.main(  # type: ignore[misc, unused-ignore]
    version_base=None, config_path="configs", config_name="scales"
)
def main(cfg: DictConfig) -> None:
    run(cfg)


if __name__ == "__main__":
    main()
