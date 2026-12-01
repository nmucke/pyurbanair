"""Autoencoder accuracy on the test splits, for the SCALES paper.

Config: configs/scales.yaml, block `autoencoder`.

    pixi run -e cuda python papers/SCALES_experiments/compute_ae.py
    # one model per process (two run side by side), a quick check:
    pixi run -e cuda python papers/SCALES_experiments/compute_ae.py \
        'autoencoder.models=[model_weights/tadpole_ae_s_realistic]' \
        autoencoder.datasets.urbantales.snapshots_per_trajectory=4

Every model of `autoencoder.models` (the size-S and size-B autoencoders,
local mode, posterior-mean latent) reconstructs whole snapshots of every test
trajectory of every dataset of `autoencoder.datasets` (UrbanTALES test split:
all 120 snapshots; Barcelona: never seen by the autoencoder, so zero-shot,
`snapshots_per_trajectory` evenly spaced in time). Only the reconstruction runs
on the GPU, under the campaign's GPU lock (`autoencoder.gpu_lock`, an flock
held per trajectory); the metrics run on the CPU afterwards. Everything is
compared with uDALES on the fluid cells, in m/s, for u, v, w and the speed |U|
(reconstructed |U| = norm of the reconstructed components). Definitions (also
in summary.json `definitions`):

  rmse, rel_l2, r2   as appendices/ae_results.tex (rel. L2 per snapshot, mean)
  nrmse              sqrt(mean_n MSE_n / U_in,n^2): RMSE in units of the
                     snapshot's inflow speed (param `velocity_magnitude`)
  psnr               20 log10(R / RMSE over u, v, w), R = range of the true
                     |U| over every evaluated snapshot of the dataset
  p999, max          99.9th percentile (from a log-binned |error| histogram,
                     bin width 0.5 %) and maximum of |error| over the cells
  error vs height    per-level sums (RMSE(z), sigma(z), variance retained)
  error vs wall      sums per (level, wall-distance bin); wall distance = EDT
                     from the fluid cell centre to the nearest building
                     (solid) cell centre, in m; the ground is not a wall here
  spectra            one-sided 1-D densities along x and y on fully fluid
                     lines, line mean removed, sum_k E dk = line variance;
                     band "canopy" = levels holding a solid cell, "above" =
                     the building-free levels
  physics            on the interior cells (surrogate_metrics.interior_cells):
                     RMS divergence, vorticity error, enstrophy
  temporal           time mean and resolved TKE 0.5 sum_c var_t(u_c) per cell
                     over the evaluated snapshots of the trajectory (about
                     the window mean, not detrended: includes inflow drift)

Outputs, in `{results_dir}/ae/<model>/`:
  model.json                  parameter counts, latent shape, compression
  <dataset>/traj_XX.nc        everything of one trajectory (existing files are
                              kept, so a crashed run resumes)
  <dataset>/summary.json      per-trajectory scalars, their mean / std / min /
                              max across trajectories, pooled values
  <dataset>/pooled.nc         profiles, wall-distance curves, spectra on a
                              common wavenumber grid, 2-D histograms
"""

from __future__ import annotations

import contextlib
import csv
import fcntl
import hashlib
import json
import os
import pathlib
import sys
from typing import Any, Iterator

import hydra
import numpy as np
import xarray as xr
from omegaconf import DictConfig

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "utils"))

import surrogate_metrics as sm  # noqa: E402

VARIABLES = ("u", "v", "w", "speed")
COMPONENTS = ("u", "v", "w")
HIST_BINS = 160
# |error| histogram for the percentiles: log10 bins from 1e-5 to 1e2 m/s.
ABS_ERR_EDGES = np.linspace(-5.0, 2.0, 1401)
BANDS = ("canopy", "above")
DIRECTIONS = ("x", "y")


# ---------------------------------------------------------------------------
# Metrics (pure numpy, tested without the model)
# ---------------------------------------------------------------------------


def set_decode_mode(model: Any, mode: str | None) -> None:
    """Make a latent generator's frozen AE, or an autoencoder, decode in spatial
    `mode` (e.g. local_blend on a local AE) wherever no mode is passed: sampling
    and the AE reconstructions. None keeps the trained mode. The latents are
    unchanged: only a mode that tiles like the trained one is accepted."""
    if mode is None:
        return
    if hasattr(model, "resolve_decode_mode"):  # latent generator
        model.resolve_decode_mode(str(mode), None)  # validates the mode for this AE
        model.spatial_mode = str(mode)
        return
    from neural_surrogates.architectures._tadpole_spatial import tiling_mode

    if tiling_mode(str(mode)) != tiling_mode(model.spatial_mode):
        raise ValueError(
            f"cannot decode a {model.spatial_mode}-mode autoencoder in {mode} mode"
        )
    model.spatial_mode = str(mode)
    model._branch_cache = None


def with_speed(fields: np.ndarray) -> np.ndarray:
    """Append |U| to (..., 3, z, y, x) velocity fields -> (..., 4, z, y, x)."""
    speed = np.sqrt((fields**2).sum(axis=-4, keepdims=True))
    return np.concatenate([fields, speed], axis=-4)


def snapshot_sums(truth: np.ndarray, recon: np.ndarray, fluid: np.ndarray) -> dict:
    """Per-variable sums over the fluid cells of one snapshot.

    `truth`, `recon` are (V, z, y, x); returns (V,) arrays `sse`, `sum`, `sum2`
    (of the truth), `rsum`, `rsum2` (of the reconstruction) and the `count`.
    """
    t = sm.fluid_values(truth[None], fluid)[0].astype(np.float64)
    r = sm.fluid_values(recon[None], fluid)[0].astype(np.float64)
    return {
        "sse": ((r - t) ** 2).sum(axis=1),
        "sum": t.sum(axis=1),
        "sum2": (t**2).sum(axis=1),
        "rsum": r.sum(axis=1),
        "rsum2": (r**2).sum(axis=1),
        "count": np.full(len(t), float(t.shape[1])),
    }


def metrics_from_sums(s: dict) -> dict:
    """RMSE, relative L2 and R² per variable from (possibly summed) sums."""
    count = np.maximum(s["count"], 1.0)
    sst = s["sum2"] - s["sum"] ** 2 / count
    return {
        "rmse": np.sqrt(s["sse"] / count),
        "rel_l2": np.sqrt(s["sse"] / np.maximum(s["sum2"], 1e-30)),
        "r2": 1.0 - s["sse"] / np.maximum(sst, 1e-30),
    }


def variance_ratio(s: dict) -> np.ndarray:
    """Variance of the reconstruction over that of the truth, about their own
    means, from sums with `rsum`, `rsum2` (any leading shape)."""
    count = np.maximum(s["count"], 1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        var_t = s["sum2"] / count - (s["sum"] / count) ** 2
        var_r = s["rsum2"] / count - (s["rsum"] / count) ** 2
        return var_r / var_t


def level_sums(truth: np.ndarray, recon: np.ndarray, fluid: np.ndarray) -> dict:
    """Per-variable, per-level sums over fluid cells: (V, z) `sse`, `sum`,
    `sum2`, `rsum`, `rsum2` (truth and reconstruction) and (z,) `count`."""
    m = fluid[None].astype(np.float64)
    t, r = truth.astype(np.float64) * m, recon.astype(np.float64) * m
    return {
        "sse": ((r - t) ** 2).sum(axis=(2, 3)),
        "sum": t.sum(axis=(2, 3)),
        "sum2": (t**2).sum(axis=(2, 3)),
        "rsum": r.sum(axis=(2, 3)),
        "rsum2": (r**2).sum(axis=(2, 3)),
        "count": fluid.sum(axis=(1, 2)).astype(np.float64),
    }


def add_sums(a: dict | None, b: dict) -> dict:
    return dict(b) if a is None else {k: a[k] + b[k] for k in a}


def psnr(rmse: float, data_range: float) -> float:
    return float(20.0 * np.log10(data_range / max(rmse, 1e-12)))


def building_heights(fluid: np.ndarray, dz: float) -> dict:
    """Mean (over built columns) and maximum building height and the plan-area
    fraction from a (z, y, x) fluid mask, assuming buildings stand on the ground."""
    h = (~fluid.astype(bool)).sum(axis=0) * dz
    built = h[h > 0]
    return {
        "mean_building_height_m": float(built.mean()) if built.size else 0.0,
        "max_building_height_m": float(h.max()),
        "plan_area_fraction": float((h > 0).mean()),
    }


def wall_distance(fluid: np.ndarray, spacing: tuple[float, float, float]) -> np.ndarray:
    """(z, y, x) distance [m] from each cell centre to the nearest solid cell
    centre (0 in solid cells, inf without any solid cell)."""
    from scipy.ndimage import distance_transform_edt

    if fluid.all():
        return np.full(fluid.shape, np.inf)
    return distance_transform_edt(fluid, sampling=spacing)


def distance_bins(distance: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Bin index of every cell for right-closed bins (e_i, e_{i+1}]."""
    return np.clip(np.digitize(distance, edges, right=True) - 1, 0, len(edges) - 2)


def binned_sums(
    truth: np.ndarray, recon: np.ndarray, fluid: np.ndarray, bins: np.ndarray, n: int
) -> dict:
    """Per-variable sums over the fluid cells of each (level, bin) group:
    (V, z, n) `sse`, `sum`, `sum2`, `rsum`, `rsum2` and (z, n) `count`.
    `bins` is the (z, y, x) bin index of every cell."""
    nz = fluid.shape[0]
    cells = np.flatnonzero(fluid)
    group = (cells // (fluid.shape[1] * fluid.shape[2])) * n + bins.ravel()[cells]
    size = nz * n
    t = sm.fluid_values(truth[None], fluid)[0].astype(np.float64)
    r = sm.fluid_values(recon[None], fluid)[0].astype(np.float64)
    out: dict[str, Any] = {}
    for key, vals in (
        ("sse", (r - t) ** 2),
        ("sum", t),
        ("sum2", t**2),
        ("rsum", r),
        ("rsum2", r**2),
    ):
        out[key] = np.stack(
            [np.bincount(group, v, minlength=size) for v in vals]
        ).reshape(len(t), nz, n)
    out["count"] = np.bincount(group, minlength=size).reshape(nz, n).astype(float)
    return out


def abs_error_histogram(err: np.ndarray) -> np.ndarray:
    """(V, nbins) counts of log10 |error| of (V, n) errors on ABS_ERR_EDGES
    (values below / above the range go to the first / last bin)."""
    lo, hi = ABS_ERR_EDGES[0], ABS_ERR_EDGES[-1]
    with np.errstate(divide="ignore"):
        logs = np.clip(np.log10(np.abs(err)), lo, hi - 1e-9)
    return np.stack(
        [np.histogram(x, bins=len(ABS_ERR_EDGES) - 1, range=(lo, hi))[0] for x in logs]
    )


def histogram_quantile(counts: np.ndarray, q: float) -> np.ndarray:
    """(V,) value [m/s] of quantile `q` of |error| from (V, nbins) counts on
    ABS_ERR_EDGES (upper edge of the bin holding it)."""
    cum = np.cumsum(counts, axis=-1)
    idx = (cum >= q * cum[..., -1:]).argmax(axis=-1)
    return np.asarray(10.0 ** ABS_ERR_EDGES[idx + 1])


def line_spectra(
    fields: np.ndarray, fluid: np.ndarray, levels: np.ndarray, axis: str, d: float
) -> tuple[np.ndarray, np.ndarray, int]:
    """Summed 1-D spectral densities along `axis` ('x' or 'y') of the fully
    fluid lines on `levels` of one (C, z, y, x) snapshot.

    Per line, its mean removed, E(k) = w_k |FFT_k / n|² / dk (w_k = 2 except
    at the even-n Nyquist bin), so that sum_k E dk = the line variance; k =
    2 pi m / (n d) without k = 0. Returns (k, sum of E over the lines (C, nk),
    number of lines); divide by the lines for the mean."""
    sub = fields[:, levels].astype(np.float64)
    m = fluid[levels]
    if axis == "x":
        ok = m.all(axis=-1)  # (nl, ny)
        lines = sub[:, ok]  # (C, L, nx)
    else:
        ok = m.all(axis=-2)  # (nl, nx)
        lines = np.moveaxis(sub, -2, -1)[:, ok]  # (C, L, ny)
    n = fields.shape[-1] if axis == "x" else fields.shape[-2]
    k = 2 * np.pi * np.fft.rfftfreq(n, d=d)
    weight = np.full(k.size, 2.0)
    if n % 2 == 0:
        weight[-1] = 1.0
    if lines.shape[1] == 0:
        return k[1:], np.zeros((fields.shape[0], k.size - 1)), 0
    coef = np.fft.rfft(lines - lines.mean(axis=-1, keepdims=True), axis=-1)
    power = (np.abs(coef) ** 2).sum(axis=1) * weight / (n**2 * k[1])
    return k[1:], power[:, 1:], int(lines.shape[1])


def to_common_k(k: np.ndarray, e: np.ndarray, k_common: np.ndarray) -> np.ndarray:
    """Log-log interpolation of (V, nk) densities onto `k_common` (k > 0)."""
    out = np.full((e.shape[0], k_common.size), np.nan)
    for i in range(e.shape[0]):
        ok = (k > 0) & np.isfinite(e[i]) & (e[i] > 0)
        if ok.sum() >= 2:
            out[i] = np.exp(
                np.interp(np.log(k_common), np.log(k[ok]), np.log(e[i, ok]))
            )
    return out


def log_spectral_distance(e_recon: np.ndarray, e_true: np.ndarray) -> np.ndarray:
    """(C,) RMS over the wavenumbers of 10 log10(E_recon / E_true) [dB]."""
    with np.errstate(divide="ignore", invalid="ignore"):
        d = 10 * np.log10(e_recon / e_true)
    d = np.where(np.isfinite(d), d, np.nan)
    return np.sqrt(np.nanmean(d**2, axis=-1))


LSD_BINS_PER_DECADE = 10


def log_spectral_distance_logk(
    k: np.ndarray,
    e_recon: np.ndarray,
    e_true: np.ndarray,
    bins_per_decade: int = LSD_BINS_PER_DECADE,
) -> np.ndarray:
    """(C,) log-spectral distance [dB] on log-spaced wavenumber bins: both
    (C, nk) spectra are averaged within `bins_per_decade` geometric bins
    between the smallest and largest nonzero k (empty bins dropped), and the
    RMS of 10 log10(E_recon / E_true) is taken over the bins, so every scale
    range counts equally (log_spectral_distance weights the many small-scale
    wavenumbers of the linear FFT grid)."""
    k = np.asarray(k, dtype=np.float64)
    e_recon, e_true = np.atleast_2d(e_recon), np.atleast_2d(e_true)
    pos = k > 0
    lo, hi = np.log10(k[pos].min()), np.log10(k[pos].max())
    n = max(int(np.ceil((hi - lo) * bins_per_decade)), 1)
    idx = np.clip(
        np.floor((np.log10(np.where(pos, k, 1.0)) - lo) / (hi - lo + 1e-12) * n),
        0,
        n - 1,
    )
    idx = np.where(pos, idx, -1).astype(int)
    used = [b for b in range(n) if (idx == b).any()]
    br = np.stack([e_recon[..., idx == b].mean(axis=-1) for b in used], axis=-1)
    bt = np.stack([e_true[..., idx == b].mean(axis=-1) for b in used], axis=-1)
    return log_spectral_distance(br, bt)


def band_energy_ratio(
    k: np.ndarray, e_recon: np.ndarray, e_true: np.ndarray, k_min: float = 0.0
) -> np.ndarray:
    """(C,) sum_{k > k_min} E_recon / sum_{k > k_min} E_true (uniform dk)."""
    sel = k > k_min
    return e_recon[..., sel].sum(axis=-1) / e_true[..., sel].sum(axis=-1)


def physics_sums(
    truth: np.ndarray,
    recon: np.ndarray,
    interior: np.ndarray,
    spacing: tuple[float, float, float],
) -> dict:
    """Mean squares over the interior cells of one (3, z, y, x) snapshot: the
    divergence of truth and reconstruction, |omega|² (enstrophy x 2) of both
    and |omega_recon - omega_true|² (surrogate_metrics' central differences)."""
    cells = np.flatnonzero(interior)
    out = {}
    vort = {}
    for name, f in (("true", truth), ("recon", recon)):
        div = np.take(sm.divergence(f[None], spacing)[0], cells)
        out[f"div_ms_{name}"] = float((div.astype(np.float64) ** 2).mean())
        vort[name] = np.take(
            sm.vorticity(f[None], spacing)[0].reshape(3, -1), cells, -1
        ).astype(np.float64)
        out[f"omega_ms_{name}"] = float((vort[name] ** 2).sum(axis=0).mean())
    out["omega_err_ms"] = float(((vort["recon"] - vort["true"]) ** 2).sum(0).mean())
    return out


def temporal_sums(truths: np.ndarray, recons: np.ndarray, fluid: np.ndarray) -> dict:
    """Per-level sums over fluid cells of the time statistics of one trajectory
    ((T, 3, z, y, x) truths and reconstructions): (3, z) `mean_sse` (squared
    error of the time mean) and `mean_sum2` (squared true time mean); (z,)
    `tke_true`, `tke_recon` (sums of the per-cell resolved TKE 0.5 sum_c
    var_t), `tke_sse` (squared TKE error), `tke_true2`; (z,) `count`."""
    nz = fluid.shape[0]
    out: dict[str, Any] = {
        k: np.zeros((3, nz)) for k in ("mean_sse", "mean_sum2", "var_true", "var_recon")
    }
    out |= {k: np.zeros(nz) for k in ("tke_true", "tke_recon", "tke_sse", "tke_true2")}
    out["count"] = fluid.sum(axis=(1, 2)).astype(float)
    for z in range(nz):
        m = fluid[z]
        t = truths[:, :, z][:, :, m].astype(np.float64)  # (T, 3, n)
        r = recons[:, :, z][:, :, m].astype(np.float64)
        mt, mr = t.mean(axis=0), r.mean(axis=0)
        vt, vr = t.var(axis=0), r.var(axis=0)
        kt, kr = 0.5 * vt.sum(axis=0), 0.5 * vr.sum(axis=0)
        out["mean_sse"][:, z] = ((mr - mt) ** 2).sum(axis=1)
        out["mean_sum2"][:, z] = (mt**2).sum(axis=1)
        out["var_true"][:, z] = vt.sum(axis=1)
        out["var_recon"][:, z] = vr.sum(axis=1)
        out["tke_true"][z] = kt.sum()
        out["tke_recon"][z] = kr.sum()
        out["tke_sse"][z] = ((kr - kt) ** 2).sum()
        out["tke_true2"][z] = (kt**2).sum()
    return out


def histogram2d(
    truth: np.ndarray, recon: np.ndarray, bins: int = HIST_BINS
) -> tuple[np.ndarray, np.ndarray]:
    """(V, bins, bins) counts of (true, reconstructed) pairs and (V, bins + 1)
    edges spanning the 0.01-99.99 % range of the truth per variable."""
    counts = np.zeros((truth.shape[0], bins, bins))
    edges = np.zeros((truth.shape[0], bins + 1))
    for i in range(truth.shape[0]):
        lo, hi = np.percentile(truth[i], [0.01, 99.99])
        edges[i] = np.linspace(lo, hi, bins + 1)
        counts[i], _, _ = np.histogram2d(truth[i], recon[i], bins=[edges[i]] * 2)
    return counts, edges


def snapshot_times(t_len: int, n: int | None) -> list[int]:
    """`n` snapshot indices evenly spaced over 0..t_len-1 (all if None)."""
    if n is None or n >= t_len:
        return list(range(t_len))
    return sorted({int(round(t)) for t in np.linspace(0, t_len - 1, int(n))})


def seen_in_training(data_dir: str | pathlib.Path) -> set[str]:
    """Test geometries whose STL file is byte-identical to a train/val one
    (empty if the dataset's geometries.csv is not available)."""
    root = pathlib.Path(data_dir)
    index = root / "geometries.csv"
    if not index.exists():
        return set()
    with open(index) as f:
        rows = list(csv.DictReader(f))

    def digest(stl: str) -> str:
        return hashlib.md5((root / "geometries" / stl).read_bytes()).hexdigest()

    other = {digest(r["stl_file"]) for r in rows if r["split"] != "test"}
    return {
        r["stl_file"].removesuffix(".stl")
        for r in rows
        if r["split"] == "test" and digest(r["stl_file"]) in other
    }


def write_json(data: Any, path: pathlib.Path) -> None:
    def native(x: Any) -> Any:
        if isinstance(x, np.ndarray):
            return x.tolist()
        if isinstance(x, (np.floating, np.integer)):
            return x.item()
        if isinstance(x, np.bool_):
            return bool(x)
        raise TypeError(type(x))

    path.write_text(json.dumps(data, indent=2, default=native))


# ---------------------------------------------------------------------------
# One trajectory (pure numpy, tested without the model)
# ---------------------------------------------------------------------------


def evaluate_trajectory(
    truths: np.ndarray,
    recons: np.ndarray,
    fluid: np.ndarray,
    spacing: tuple[float, float, float],
    z: np.ndarray,
    times: np.ndarray,
    inflow: np.ndarray,
    angle: np.ndarray,
    distance_edges: np.ndarray,
    hist_values: int,
    rng: np.random.Generator,
    attrs: dict,
) -> xr.Dataset:
    """Every per-trajectory statistic of (T, 3, z, y, x) truths and
    reconstructions, as one small Dataset."""
    dz, dy, dx = spacing
    n_t = len(truths)
    nv = len(VARIABLES)
    n_d = len(distance_edges) - 1
    dbin = distance_bins(wall_distance(fluid, spacing), distance_edges)
    interior = sm.interior_cells(fluid)
    open_levels = np.flatnonzero(fluid.all(axis=(1, 2)))
    k_c = int(open_levels[0]) if open_levels.size else fluid.shape[0]
    levels = {
        "canopy": np.arange(0, k_c),
        "above": np.arange(k_c, fluid.shape[0]),
    }
    snap = {k: np.zeros((n_t, nv)) for k in ("sse", "sum", "sum2", "rsum", "rsum2")}
    snap["count"] = np.zeros((n_t, nv))
    snap_max = np.zeros((n_t, nv))
    speed_range = np.zeros((n_t, 2))
    phys: dict[str, np.ndarray] = {}
    lv, wd, err_hist = None, None, np.zeros((nv, len(ABS_ERR_EDGES) - 1))
    spec: dict[str, Any] = {}
    h_t, h_r = [], []
    cells = np.flatnonzero(fluid)
    for n in range(n_t):
        truth, recon = with_speed(truths[n]), with_speed(recons[n])
        s = snapshot_sums(truth, recon, fluid)
        for key in snap:
            snap[key][n] = s[key]
        t = sm.fluid_values(truth[None], fluid)[0]
        r = sm.fluid_values(recon[None], fluid)[0]
        err = r - t
        snap_max[n] = np.abs(err).max(axis=1)
        err_hist += abs_error_histogram(err)
        speed_range[n] = (t[3].min(), t[3].max())
        lv = add_sums(lv, level_sums(truth, recon, fluid))
        wd = add_sums(wd, binned_sums(truth, recon, fluid, dbin, n_d))
        for key, val in physics_sums(truths[n], recons[n], interior, spacing).items():
            phys.setdefault(key, np.zeros(n_t))[n] = val
        for band, lev in levels.items():
            for axis, d in (("x", dx), ("y", dy)):
                k, et, n_lines = line_spectra(truths[n], fluid, lev, axis, d)
                _, er, _ = line_spectra(recons[n], fluid, lev, axis, d)
                key = f"{axis}_{band}"
                if key not in spec:
                    spec[key] = [k, np.zeros_like(et), np.zeros_like(er), 0]
                spec[key][1] += et
                spec[key][2] += er
                spec[key][3] += n_lines
        keep = rng.choice(len(cells), min(len(cells), hist_values), replace=False)
        h_t.append(t[:, keep])
        h_r.append(r[:, keep])
    assert lv is not None and wd is not None
    tmp = temporal_sums(truths, recons, fluid)

    var = list(VARIABLES)
    sd = ("snapshot", "variable")
    data: dict[str, Any] = {f"snap_{k}": (sd, v) for k, v in snap.items()}
    data["snap_max_abs_err"] = (sd, snap_max)
    data["speed_min"] = ("snapshot", speed_range[:, 0])
    data["speed_max"] = ("snapshot", speed_range[:, 1])
    data["time"] = ("snapshot", np.asarray(times, float))
    data["inflow_speed"] = ("snapshot", np.asarray(inflow, float))
    data["inflow_angle"] = ("snapshot", np.asarray(angle, float))
    data |= {f"phys_{k}": ("snapshot", v) for k, v in phys.items()}
    data["abs_err_counts"] = (("variable", "err_bin"), err_hist)
    for k, v in lv.items():
        data[f"level_{k}"] = (("z",) if k == "count" else ("variable", "z"), v)
    for k, v in wd.items():
        data[f"wall_{k}"] = (
            (("z", "dist_bin"), v)
            if k == "count"
            else (("variable", "z", "dist_bin"), v)
        )
    for k, v in tmp.items():
        data[f"tmp_{k}"] = (("z",), v) if v.ndim == 1 else (("component", "z"), v)
    coords: dict[str, Any] = {
        "variable": var,
        "component": list(COMPONENTS),
        "z": z,
        "dist_edge": distance_edges,
        "err_edge": ABS_ERR_EDGES,
    }
    for key, (k, et, er, n_lines) in spec.items():
        kd = f"k_{key[0]}"
        coords[kd] = k
        data[f"spec_true_{key}"] = (("component", kd), et / max(n_lines, 1))
        data[f"spec_recon_{key}"] = (("component", kd), er / max(n_lines, 1))
        data[f"spec_lines_{key}"] = ((), n_lines / n_t)
    data["hist_truth"] = (("variable", "hist_sample"), np.concatenate(h_t, 1))
    data["hist_recon"] = (("variable", "hist_sample"), np.concatenate(h_r, 1))
    band_cells = {
        b: float(fluid[lev].sum()) for b, lev in levels.items()
    }  # fluid cells per band, for the line coverage
    return xr.Dataset(
        data,
        coords=coords,
        attrs=attrs
        | building_heights(fluid, dz)
        | {
            "grid": list(fluid.shape),
            "dz": dz,
            "dy": dy,
            "dx": dx,
            "k_c": k_c,
            "fluid_cells": int(fluid.sum()),
            "interior_cells": int(interior.sum()),
            "canopy_fluid_cells": band_cells["canopy"],
            "above_fluid_cells": band_cells["above"],
        },
    )


# ---------------------------------------------------------------------------
# Aggregation over trajectories (pure, tested without the model)
# ---------------------------------------------------------------------------


def trajectory_scalars(
    ds: xr.Dataset, latent_cell_m: float, speed_range: float | None = None
) -> dict[str, float]:
    """Flat dict of every scalar metric of one trajectory file. `psnr` uses
    `speed_range` (the dataset's true |U| range; that of the trajectory if None)."""
    out: dict[str, float] = {}
    sums = {
        k: ds[f"snap_{k}"].values.sum(axis=0) for k in ("sse", "sum", "sum2", "count")
    }
    m = metrics_from_sums(sums)
    snap = {k: ds[f"snap_{k}"].values for k in ("sse", "sum2", "count")}
    rel = np.sqrt(snap["sse"] / np.maximum(snap["sum2"], 1e-30)).mean(axis=0)
    u_in = ds["inflow_speed"].values[:, None]
    nrmse = np.sqrt((snap["sse"] / snap["count"] / u_in**2).mean(axis=0))
    p999 = histogram_quantile(ds["abs_err_counts"].values, 0.999)
    vmax = ds["snap_max_abs_err"].values.max(axis=0)
    var_ratio = variance_ratio(
        {
            k: ds[f"snap_{k}"].values.sum(axis=0)
            for k in ("sum", "sum2", "rsum", "rsum2", "count")
        }
    )
    for i, v in enumerate(VARIABLES):
        out[f"rmse_{v}"] = float(m["rmse"][i])
        out[f"r2_{v}"] = float(m["r2"][i])
        out[f"rel_l2_{v}"] = float(rel[i])
        out[f"nrmse_{v}"] = float(nrmse[i])
        out[f"p999_{v}"] = float(p999[i])
        out[f"max_{v}"] = float(vmax[i])
        out[f"var_ratio_{v}"] = float(var_ratio[i])
    # u, v, w pooled: sums over the three components.
    sse3, cnt3 = snap["sse"][:, :3].sum(axis=1), snap["count"][:, :3].sum(axis=1)
    s3 = {k: v[:3].sum(keepdims=True) for k, v in sums.items()}
    sst3 = (sums["sum2"] - sums["sum"] ** 2 / sums["count"])[:3].sum()
    out["rmse_uvw"] = float(np.sqrt(sse3.sum() / cnt3.sum()))
    out["nrmse_uvw"] = float(np.sqrt((sse3 / cnt3 / u_in[:, 0] ** 2).mean()))
    out["rel_l2_uvw"] = float(np.sqrt(sse3 / snap["sum2"][:, :3].sum(axis=1)).mean())
    out["r2_uvw"] = float(1.0 - s3["sse"][0] / sst3)
    out["p999_uvw"] = float(
        histogram_quantile(
            ds["abs_err_counts"].values[:3].sum(axis=0, keepdims=True), 0.999
        )[0]
    )
    out["max_uvw"] = float(vmax[:3].max())
    sums5 = {
        k: ds[f"snap_{k}"].values.sum(axis=0)[:3]
        for k in ("sum", "sum2", "rsum", "rsum2", "count")
    }
    count = sums5["count"]
    var_t = (sums5["sum2"] / count - (sums5["sum"] / count) ** 2).sum()
    var_r = (sums5["rsum2"] / count - (sums5["rsum"] / count) ** 2).sum()
    out["var_ratio_uvw"] = float(var_r / var_t)
    rng = float(ds["speed_max"].max() - ds["speed_min"].min())
    out["psnr"] = psnr(out["rmse_uvw"], rng if speed_range is None else speed_range)
    # Physics (interior cells, mean over the snapshots of the mean squares).
    p = {
        k: float(ds[f"phys_{k}"].mean())
        for k in (
            "div_ms_true",
            "div_ms_recon",
            "omega_ms_true",
            "omega_ms_recon",
            "omega_err_ms",
        )
    }
    out["div_rms_true"] = np.sqrt(p["div_ms_true"])
    out["div_rms_recon"] = np.sqrt(p["div_ms_recon"])
    out["div_ratio"] = out["div_rms_recon"] / out["div_rms_true"]
    out["omega_rms_true"] = np.sqrt(p["omega_ms_true"])
    out["omega_rmse"] = np.sqrt(p["omega_err_ms"])
    out["omega_rel_rmse"] = out["omega_rmse"] / out["omega_rms_true"]
    out["enstrophy_ratio"] = p["omega_ms_recon"] / p["omega_ms_true"]
    # Temporal statistics.
    cnt = ds["tmp_count"].values.sum()
    mean_sse = ds["tmp_mean_sse"].values.sum(axis=1)
    for i, c in enumerate(COMPONENTS):
        out[f"mean_rmse_{c}"] = float(np.sqrt(mean_sse[i] / cnt))
    out["mean_rmse_uvw"] = float(np.sqrt(mean_sse.sum() / (3 * cnt)))
    out["mean_rel_l2"] = float(
        np.sqrt(mean_sse.sum() / ds["tmp_mean_sum2"].values.sum())
    )
    kt, kr = ds["tmp_tke_true"].values.sum(), ds["tmp_tke_recon"].values.sum()
    out["tke_true_mean"] = float(kt / cnt)
    out["tke_ratio"] = float(kr / kt)
    out["tke_rmse"] = float(np.sqrt(ds["tmp_tke_sse"].values.sum() / cnt))
    out["tke_rel_rmse"] = float(
        np.sqrt(ds["tmp_tke_sse"].values.sum() / ds["tmp_tke_true2"].values.sum())
    )
    vt, vr = ds["tmp_var_true"].values.sum(axis=1), ds["tmp_var_recon"].values.sum(
        axis=1
    )
    for i, c in enumerate(COMPONENTS):
        out[f"tvar_ratio_{c}"] = float(vr[i] / vt[i])
    # Spectra: per direction, band and component.
    k_sub = np.pi / latent_cell_m  # wavelengths below two latent cells
    k_small = 2 * np.pi / (8 * float(ds.attrs["dx"]))  # below 8 grid cells
    for d in DIRECTIONS:
        for b in BANDS:
            key = f"{d}_{b}"
            out[f"lines_{key}"] = float(ds[f"spec_lines_{key}"])
            if out[f"lines_{key}"] == 0:
                continue
            k = ds[f"k_{d}"].values
            et, er = ds[f"spec_true_{key}"].values, ds[f"spec_recon_{key}"].values
            lsd = log_spectral_distance(er, et)
            tot = band_energy_ratio(k, er, et)
            sub = band_energy_ratio(k, er, et, k_sub)
            small = band_energy_ratio(k, er, et, k_small)
            # u, v, w together: energies summed over the components.
            ets, ers = et.sum(axis=0, keepdims=True), er.sum(axis=0, keepdims=True)
            out[f"lsd_{key}_uvw"] = float(log_spectral_distance(ers, ets)[0])
            out[f"eratio_{key}_uvw"] = float(band_energy_ratio(k, ers, ets)[0])
            out[f"eratio_sub_{key}_uvw"] = float(
                band_energy_ratio(k, ers, ets, k_sub)[0]
            )
            out[f"eratio_small_{key}_uvw"] = float(
                band_energy_ratio(k, ers, ets, k_small)[0]
            )
            for i, c in enumerate(COMPONENTS):
                out[f"lsd_{key}_{c}"] = float(lsd[i])
                out[f"eratio_{key}_{c}"] = float(tot[i])
                out[f"eratio_sub_{key}_{c}"] = float(sub[i])
                out[f"eratio_small_{key}_{c}"] = float(small[i])
    return {k: float(v) for k, v in out.items()}


def across(values: list[dict[str, float]]) -> dict[str, dict[str, float]]:
    """mean, std (population), min, max across trajectories of every key
    present in all of them."""
    keys = [k for k in values[0] if all(k in v for v in values)]
    out = {}
    for k in keys:
        x = np.array([v[k] for v in values], dtype=float)
        out[k] = {
            "mean": float(np.mean(x)),
            "std": float(np.std(x)),
            "min": float(np.min(x)),
            "max": float(np.max(x)),
        }
    return out


def aggregate(
    folder: pathlib.Path, model_info: dict, seen: set[str], dataset: str
) -> dict:
    """summary.json and pooled.nc of one (model, dataset) folder of traj_XX.nc."""
    files = sorted(folder.glob("traj_*.nc"))
    dss = []
    for f in files:
        with xr.open_dataset(f) as ds:
            dss.append(ds.load())
    latent_cell = model_info["latent_cell_m"]
    # One PSNR convention: the true |U| range over every evaluated snapshot of
    # the dataset (split).
    s_rng = float(
        max(ds["speed_max"].max() for ds in dss)
        - min(ds["speed_min"].min() for ds in dss)
    )
    trajs = []
    for ds in dss:
        a = dict(ds.attrs)
        trajs.append(
            {
                "traj": int(a["traj"]),
                "sample": a["sample"],
                "geometry": a["geometry"],
                "seen_in_training": a["geometry"] in seen,
                "grid": [int(g) for g in np.atleast_1d(a["grid"])],
                "mean_building_height_m": float(a["mean_building_height_m"]),
                "max_building_height_m": float(a["max_building_height_m"]),
                "plan_area_fraction": float(a["plan_area_fraction"]),
                "k_c": int(a["k_c"]),
                "dx_m": float(a["dx"]),
                "num_snapshots": int(ds.sizes["snapshot"]),
                "inflow_speed_mean": float(ds["inflow_speed"].mean()),
                "inflow_angle_mean": float(ds["inflow_angle"].mean()),
                "inflow_angle_std": float(ds["inflow_angle"].std()),
                "line_coverage": {
                    f"{d}_{b}": float(ds[f"spec_lines_{d}_{b}"])
                    * (a["grid"][2] if d == "x" else a["grid"][1])
                    / max(float(a[f"{b}_fluid_cells"]), 1.0)
                    for d in DIRECTIONS
                    for b in BANDS
                },
                "metrics": trajectory_scalars(ds, latent_cell, s_rng),
            }
        )
    scal = [t["metrics"] for t in trajs]
    groups = {"all": scal}
    if seen:
        groups["seen"] = [t["metrics"] for t in trajs if t["seen_in_training"]]
        groups["unseen"] = [t["metrics"] for t in trajs if not t["seen_in_training"]]

    # Pooled over trajectories (sums), for the dataset-level values.
    pooled_snap = {
        k: sum(ds[f"snap_{k}"].values.sum(axis=0) for ds in dss)
        for k in ("sse", "sum", "sum2", "rsum", "rsum2", "count")
    }
    pm = metrics_from_sums(pooled_snap)
    rmse_uvw = float(
        np.sqrt(pooled_snap["sse"][:3].sum() / pooled_snap["count"][:3].sum())
    )
    sse3 = np.concatenate([ds["snap_sse"].values[:, :3].sum(axis=1) for ds in dss])
    cnt3 = np.concatenate([ds["snap_count"].values[:, :3].sum(axis=1) for ds in dss])
    u_in = np.concatenate([ds["inflow_speed"].values for ds in dss])
    pooled = {
        "per_variable": {
            v: {"rmse": float(pm["rmse"][i]), "r2": float(pm["r2"][i])}
            for i, v in enumerate(VARIABLES)
        },
        "rmse_uvw": rmse_uvw,
        "nrmse_uvw": float(np.sqrt((sse3 / cnt3 / u_in**2).mean())),
        "speed_range_m_s": s_rng,
        "psnr": psnr(rmse_uvw, s_rng),
        "p999": dict(
            zip(
                VARIABLES,
                histogram_quantile(
                    sum(ds["abs_err_counts"].values for ds in dss), 0.999
                ).tolist(),
            )
        ),
        "num_snapshots": int(sum(ds.sizes["snapshot"] for ds in dss)),
    }
    summary = {
        "model": model_info["name"],
        "dataset": dataset,
        "model_info": model_info,
        "definitions": DEFINITIONS,
        "trajectories": trajs,
        "across": {g: across(v) for g, v in groups.items() if v},
        "num_trajectories": {g: len(v) for g, v in groups.items()},
        "pooled": pooled,
    }
    write_json(summary, folder / "summary.json")
    write_pooled(dss, folder / "pooled.nc")
    return summary


def write_pooled(dss: list[xr.Dataset], path: pathlib.Path) -> None:
    """Profiles, wall-distance curves, spectra and 2-D histograms of one
    (model, dataset), per trajectory and pooled."""
    lv = ("sse", "sum", "sum2", "rsum", "rsum2")
    data: dict[str, Any] = {}
    for k in lv:
        data[f"level_{k}"] = (
            ("traj", "variable", "z"),
            np.stack([d[f"level_{k}"].values for d in dss]),
        )
        data[f"wall_{k}"] = (
            ("traj", "variable", "z", "dist_bin"),
            np.stack([d[f"wall_{k}"].values for d in dss]),
        )
    data["level_count"] = (
        ("traj", "z"),
        np.stack([d["level_count"].values for d in dss]),
    )
    data["wall_count"] = (
        ("traj", "z", "dist_bin"),
        np.stack([d["wall_count"].values for d in dss]),
    )
    for k in ("tke_true", "tke_recon", "tke_sse", "count"):
        data[f"tmp_{k}"] = (
            ("traj", "z"),
            np.stack([d[f"tmp_{k}"].values for d in dss]),
        )
    for k in ("mean_sse", "mean_sum2", "var_true", "var_recon"):
        data[f"tmp_{k}"] = (
            ("traj", "component", "z"),
            np.stack([d[f"tmp_{k}"].values for d in dss]),
        )
    data["k_c"] = ("traj", np.array([int(d.attrs["k_c"]) for d in dss]))
    data["mean_building_height"] = (
        "traj",
        np.array([float(d.attrs["mean_building_height_m"]) for d in dss]),
    )
    data["max_building_height"] = (
        "traj",
        np.array([float(d.attrs["max_building_height_m"]) for d in dss]),
    )
    coords: dict[str, Any] = {
        "traj": [int(d.attrs["traj"]) for d in dss],
        "variable": list(VARIABLES),
        "component": list(COMPONENTS),
        "z": dss[0]["z"].values,
        "dist_edge": dss[0]["dist_edge"].values,
    }
    # Spectra on the wavenumbers of the smallest domain, weighted by lines.
    for d in DIRECTIONS:
        k_common = min((ds[f"k_{d}"].values for ds in dss), key=len)
        k_common = k_common[k_common <= min(ds[f"k_{d}"].values[-1] for ds in dss)]
        coords[f"k_{d}"] = k_common
        for b in BANDS:
            key = f"{d}_{b}"
            per = {"true": [], "recon": []}
            lines = np.array([float(ds[f"spec_lines_{key}"]) for ds in dss])
            for ds in dss:
                for s in per:
                    per[s].append(
                        to_common_k(
                            ds[f"k_{d}"].values, ds[f"spec_{s}_{key}"].values, k_common
                        )
                    )
            for s in per:
                arr = np.stack(per[s])  # (traj, C, k)
                data[f"spec_{s}_{key}"] = (("traj", "component", f"k_{d}"), arr)
                w = lines[:, None, None] / max(lines.sum(), 1.0)
                data[f"pooled_{s}_{key}"] = (
                    ("component", f"k_{d}"),
                    (
                        np.nansum(
                            np.where(lines[:, None, None] > 0, w * arr, 0.0), axis=0
                        )
                        if lines.sum() > 0
                        else np.full(arr.shape[1:], np.nan)
                    ),
                )
            data[f"lines_{key}"] = ("traj", lines)
    counts, edges = histogram2d(
        np.concatenate([d["hist_truth"].values for d in dss], axis=1),
        np.concatenate([d["hist_recon"].values for d in dss], axis=1),
    )
    data["hist_counts"] = (("variable", "true_bin", "recon_bin"), counts)
    data["hist_edges"] = (("variable", "edge"), edges)
    xr.Dataset(data, coords=coords).to_netcdf(path)


DEFINITIONS = {
    "rmse_<v>": "sqrt(mean squared error) over the fluid cells of the trajectory's snapshots [m/s]",
    "rel_l2_<v>": "||recon - true|| / ||true|| over the fluid cells per snapshot, averaged over snapshots",
    "r2_<v>": "1 - SSE/SST over the trajectory's fluid cells and snapshots, SST about their mean",
    "nrmse_<v>": "sqrt(mean_n MSE_n / U_in,n^2), U_in,n the inflow speed of snapshot n",
    "rmse_uvw / nrmse_uvw": "the same pooled over u, v, w",
    "r2_uvw": "1 - sum_c SSE_c / sum_c SST_c (u, v, w pooled, each SST about its own mean)",
    "rel_l2_uvw, p999_uvw, max_uvw, var_ratio_uvw": "the same pooled over u, v, w",
    "psnr": "20 log10(R / rmse_uvw) [dB], R = range of the true |U| over every evaluated snapshot of the dataset (pooled.speed_range_m_s)",
    "p999_<v>, max_<v>": "99.9th percentile (log-binned histogram, 0.5 % bins) and max of |error| [m/s]",
    "var_ratio_<v>": "variance of the reconstructed values over that of the true values (fluid cells and snapshots pooled)",
    "div_rms_*": "RMS of the central-difference divergence on interior cells, over cells and snapshots [1/s]",
    "div_ratio": "div_rms_recon / div_rms_true",
    "omega_rel_rmse": "RMS |omega_recon - omega_true| / RMS |omega_true| on interior cells",
    "enstrophy_ratio": "mean |omega_recon|^2 / mean |omega_true|^2 on interior cells",
    "mean_rmse_<c>": "RMSE of the time-mean field over the fluid cells [m/s]",
    "mean_rel_l2": "||mean recon - mean true|| / ||mean true|| over u, v, w and the fluid cells",
    "tke_ratio": "fluid-mean resolved TKE (0.5 sum_c var_t) of the reconstruction over that of the truth",
    "tke_rel_rmse": "||k_recon - k_true|| / ||k_true|| of the per-cell TKE fields",
    "tvar_ratio_<c>": "sum over cells of var_t(recon_c) / that of the truth",
    "lsd_<dir>_<band>_<c>": "sqrt(mean_k (10 log10 E_recon/E_true)^2) [dB] of the line-averaged spectra",
    "eratio_<dir>_<band>_<c>": "sum_k E_recon / sum_k E_true (all k > 0)",
    "eratio_sub_*": "the same for k > pi / latent cell (wavelengths below two latent cells)",
    "eratio_small_*": "the same for k > 2 pi / (8 dx) (wavelengths below 8 grid cells)",
    "band canopy / above": "levels with any solid cell / levels without; fully fluid lines only",
    "wall distance": "EDT from the fluid cell centre to the nearest solid cell centre [m] (ground excluded)",
    "across": "mean, population std, min, max across trajectories of the per-trajectory values",
    "tke_*": "temporal kinetic-energy variance 0.5 sum_c var_t(u_c) about the window mean (not detrended: includes slow inflow drift)",
}


# ---------------------------------------------------------------------------
# Model evaluation
# ---------------------------------------------------------------------------


@contextlib.contextmanager
def gpu_lock(path: str | None) -> Iterator[None]:
    """The campaign's exclusive GPU flock (same file as `flock(1)` uses)."""
    if path is None:
        yield
        return
    pathlib.Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def _reconstruct(
    model: Any, data: Any, traj: int, states: np.ndarray, dev: Any, batch: int
) -> np.ndarray:
    import torch
    from eval_common import expand

    out = []
    with torch.no_grad():
        for start in range(0, len(states), batch):
            chunk = torch.from_numpy(states[start : start + batch]).to(dev)
            b = len(chunk)
            geom = expand(data.geometry_for(traj), b, dev)
            feat = expand(data.geom_features_for(traj), b, dev)
            out.append(model(chunk, geom, feat).float().cpu().numpy())
            del chunk
            torch.cuda.empty_cache()
    return np.concatenate(out)


def _latent_shape(model: Any, data: Any, state: np.ndarray, dev: Any) -> dict:
    """Latent shape of one encoder tile (local mode)."""
    import torch
    from eval_common import expand

    tile = tuple(int(s) for s in model.encoder_crop_size)
    crop = state[None, :, : tile[0], : tile[1], : tile[2]]
    geom = data.geometry_for(0)[: tile[0], : tile[1], : tile[2]]
    feat = data.geom_features_for(0)
    if feat is not None:
        feat = feat[:, : tile[0], : tile[1], : tile[2]]
    with torch.no_grad():
        lat = model.encode(
            torch.from_numpy(np.ascontiguousarray(crop)).to(dev),
            expand(geom, 1, dev),
            expand(feat, 1, dev),
            latent_type="mode",
        )
    shape = list(lat.shape[1:])
    n_in = len(data.state_vars) * int(np.prod(tile))
    return {
        "tile_shape": list(tile),
        "latent_tile_shape": shape,
        "latent_channels": shape[0],
        "compression_per_axis": [t // s for t, s in zip(tile, shape[1:])],
        "values_per_tile_in": n_in,
        "values_per_tile_latent": int(np.prod(shape)),
        # Per velocity component (the ablation tables' definition).
        "compression_ratio": int(np.prod(tile)) / int(np.prod(shape)),
    }


def _model_info(model: Any, name: str, latent: dict, dx: float) -> dict:
    count = lambda m: int(sum(p.numel() for p in m.parameters()))  # noqa: E731
    parts = {n: count(m) for n, m in model.named_children() if n != "ae"}
    parts |= {f"ae.{n}": count(m) for n, m in model.ae.named_children()}
    return {
        "name": name,
        "size": str(getattr(model, "size", "")),
        "spatial_mode": str(model.spatial_mode),
        "parameters": count(model),
        "parameters_by_part": parts,
        "latent": latent,
        "latent_cell_m": float(dx * latent["compression_per_axis"][-1]),
    }


def run(cfg: DictConfig) -> dict:
    import torch
    from eval_common import device, grid_spacing, load_model, load_states, open_dataset

    ev = cfg.autoencoder
    dev = device(cfg.device)
    root = pathlib.Path(cfg.results_dir) / "ae"
    arch: dict[str, Any] = {}
    if ev.max_internal_batchsize is not None:
        arch["max_internal_batchsize"] = int(ev.max_internal_batchsize)
    edges = np.asarray(list(ev.wall_distance_edges_m) + [np.inf], dtype=float)
    lock = None if ev.gpu_lock is None else str(ev.gpu_lock)
    summaries = {}
    for model_dir in ev.models:
        name = pathlib.Path(model_dir).name
        model, train_cfg = load_model(model_dir, torch.device("cpu"), **arch)
        model.ae.latent_type = "mode"  # posterior mean
        set_decode_mode(model, ev.get("decode_spatial_mode"))
        info_path = root / name / "model.json"
        info = json.loads(info_path.read_text()) if info_path.exists() else None
        if info is not None:  # per velocity component, as written since 2026-11-24
            lat = info["latent"]
            lat["compression_ratio"] = int(np.prod(lat["tile_shape"])) / int(
                np.prod(lat["latent_tile_shape"])
            )
            write_json(info, info_path)
        for ds_name, ds_cfg in ev.datasets.items():
            data = open_dataset(
                train_cfg, ds_cfg.data_dir, cfg.split, random_crop_size=None
            )
            out = root / name / ds_name
            out.mkdir(parents=True, exist_ok=True)
            seen = seen_in_training(ds_cfg.data_dir)
            n_traj = len(data._state_files)
            if ev.max_trajectories is not None:
                n_traj = min(n_traj, int(ev.max_trajectories))
            for traj in range(n_traj):
                path = out / f"traj_{traj:02d}.nc"
                if path.exists():
                    continue
                state_file = data._state_files[traj]
                times = snapshot_times(
                    data._traj_lengths[traj], ds_cfg.snapshots_per_trajectory
                )
                states = load_states(data, traj, times)
                with gpu_lock(lock):
                    model.to(dev)
                    if info is None:
                        latent = _latent_shape(model, data, states[0], dev)
                        info = _model_info(
                            model, name, latent, grid_spacing(data, 0)[2]
                        )
                        info_path.parent.mkdir(parents=True, exist_ok=True)
                        write_json(info, info_path)
                    recons = _reconstruct(
                        model, data, traj, states, dev, int(ev.batch_size)
                    )
                    model.to("cpu")
                    torch.cuda.empty_cache()
                fluid = data.geometry_for(traj).numpy().astype(bool)
                param = (
                    state_file.parent.parent.parent
                    / "param"
                    / cfg.split
                    / state_file.name
                )
                with xr.open_dataset(state_file) as sds:
                    z = sds["zt"].values.astype(float)
                    time_s = sds["time"].values[times]
                    geometry = str(
                        sds.attrs.get("geometry_stl", sds.attrs.get("geometry", "?"))
                    ).removesuffix(".stl")
                with xr.open_dataset(param) as pds:
                    inflow = pds["velocity_magnitude"].values[times]
                    angle = pds["inflow_angle"].values[times]
                ds = evaluate_trajectory(
                    states,
                    recons,
                    fluid,
                    grid_spacing(data, traj),
                    z,
                    time_s,
                    inflow,
                    angle,
                    edges,
                    int(ev.hist_values_per_snapshot),
                    np.random.default_rng([int(cfg.seed), traj]),
                    {
                        "traj": traj,
                        "sample": state_file.stem.split("_")[-1],
                        "geometry": geometry,
                        "model": name,
                        "dataset": ds_name,
                        "time_indices": times,
                    },
                )
                tmp = path.with_suffix(".tmp.nc")
                ds.to_netcdf(tmp)
                os.replace(tmp, path)
                del states, recons
                m = trajectory_scalars(ds, info["latent_cell_m"])
                print(
                    f"{name} {ds_name} traj {traj} {geometry} {list(fluid.shape)}: "
                    f"rmse {m['rmse_uvw']:.3f} m/s, nrmse {m['nrmse_uvw']:.4f}, "
                    f"psnr {m['psnr']:.1f} dB",
                    flush=True,
                )
            assert info is not None
            summaries[(name, ds_name)] = aggregate(out, info, seen, ds_name)
            a = summaries[(name, ds_name)]["across"]["all"]
            print(
                f"{name} {ds_name}: nrmse {a['nrmse_uvw']['mean']:.4f} "
                f"+- {a['nrmse_uvw']['std']:.4f}, psnr {a['psnr']['mean']:.2f} dB",
                flush=True,
            )
    return summaries


@hydra.main(  # type: ignore[misc, unused-ignore]
    version_base=None, config_path="configs", config_name="scales"
)
def main(cfg: DictConfig) -> None:
    run(cfg)


if __name__ == "__main__":
    main()
