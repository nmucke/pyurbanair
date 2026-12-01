"""Spin-up generator vs a uDALES seed ensemble, for the SCALES paper.

Config: papers/SCALES_experiments/configs/scales.yaml, block `generator_ensemble`.

    # GPU stage (takes the campaign's GPU flock itself, per geometry) + CPU metrics
    OMP_NUM_THREADS=8 pixi run -e cuda python papers/SCALES_experiments/compute_fm_ensemble.py
    # metrics only, from the cached draws (CPU)
    OMP_NUM_THREADS=8 pixi run -e dev python papers/SCALES_experiments/compute_fm_ensemble.py \
        'generator_ensemble.stages=[metrics]' device=cpu
    # single-state distributions and spectra, then the summary (CPU)
    OMP_NUM_THREADS=8 pixi run -e dev python papers/SCALES_experiments/compute_fm_ensemble.py \
        'generator_ensemble.stages=[state_metrics,summarize]' device=cpu

The seed ensemble `ensemble_dir` holds, per test geometry of the reference
corpus (`data_dir`, split `split`), `state/sample_XXXX/member_YYYY.nc`: 63-64
uDALES runs of test trajectory XXXX (same geometry, grid, spin-up and inflow
parameters) that differ only in their seeds (initial-condition noise and
synthetic inlet turbulence), each stored at the reference's first frame
(after `spinup_time_s` of spin-up, 300-1500 s). The generator draws
`num_draws` samples per geometry with the conditioning the corpus loader gives
that frame: geometry + `params_hist_for(traj, 0)`, the first inflow row
repeated over the 12-step history (`constant_prehistory`, the cold start; the
uDALES spin-up also runs at constant inflow). Draw k's initial noise depends
only on (`seed`, sample, k) (as in scripts/surrogate/evaluate_latent_generator_ensemble.py).
Sources per geometry (u, v, w and |U| = speed, fluid cells, m/s):

  real       the uDALES members (n = 63-64)
  generated  the generator's draws (M = num_draws, Euler, model default steps)
  ae_recon   each member through the frozen autoencoder (paired with its
             member: the ceiling a decoded latent can reach)

Per-cell ensemble moments mu_S, s_S^2 (ddof 1) of each source. Scalars, per
variable (u, v, w, speed) and for "uvw" (u, v, w pooled):

  mean_rmse     sqrt(mean_cells (mu_S - mu_R)^2): RMSE of the ensemble mean
                (includes the sampling noise s_S^2/M + s_R^2/n; read it
                against the split-half floor)
  std_ratio     sqrt(sum s_S^2 / sum s_R^2) (ge.spread); std_corr: Pearson
                correlation of the s_S and s_R maps
  ssr           spread-skill ratio, every member as truth y_r:
                sqrt((M+1)/M sum s_S^2) / sqrt(mean_r sum (mu_S - y_r)^2)
                (1 = calibrated, < 1 under-dispersed)
  crps          fair CRPS of the ensemble at `num_points` fixed fluid cells
                (where the members vary), every member as truth; the `real`
                row is the leave-one-out CRPS of the members; crps_ratio =
                CRPS_S / CRPS_real (1 = as good as another uDALES run)
  rank_*        rank histograms of each member within the ensemble
                (randomised ties, `rank_bins` bins; ae_recon and real leave
                the member's own pair out), overall, per height band and per
                wall-distance bin. Flatness: ri = sum_k |p_k - 1/K| (0 =
                flat), outer = mass of the two outer bins (flat 2/K)
  energy_distance  unbiased energy distance of the whole fields (RMS over u,
                v, w and fluid cells; ge.energy_distance), _rel over the
                members' mean pairwise distance
  tke_ratio     sum_cells k_S / sum_cells k_R, k = 0.5 sum_c s_c^2 (ensemble
                TKE); tke_corr: correlation of the k maps
  length_ratio  integral length scale of the ensemble fluctuations S over R,
                mean over components, levels and directions

Split-half (`num_splits` random splits of the members into halves A, B of
floor(n/2)): real A vs real B (the sampling floor), a random half-size subset
of `generated` vs B (like-for-like) and ae_recon of A vs B, for mean_rmse,
std_ratio, std_corr, ssr, crps, energy distance. The same splits give the
convergence curves: subsets of size m in `ensemble_sizes` of real A and of
`generated` against B.

Single-state distributions and spectra (stage `state_metrics`, after Park &
Lee 2026, docs/papers/park_lee2026_ssrolling.pdf), "S vs R" for a set of
members S against reference members R; u_ref = the geometry's inflow speed
(`velocity_magnitude`), H = mean building height (surrogate_metrics.
mean_building_height), k_c = canopy-top level (surrogate_metrics.
canopy_level: the lowest level without a solid cell, as compute_rollout*),
the pedestrian level = the cell centre nearest 2 m (k = 0):

  pdf_w1_vel    1-Wasserstein distance (compute_fm.weighted_w1) between the
                pooled (members x fluid cells) values of u'_c / u_ref of S and
                of R, u' = u minus that set's own per-cell ensemble mean, per
                component c in u, v, w and level (pedestrian, k_c); the mean
                over the 3 components and 2 levels (_pedestrian, _canopy_top:
                per level; _<level>_<c> per component)
  pdf_w1_vort   W1 of omega_c H / u_ref (surrogate_metrics.vorticity, central
                differences) on the interior fluid cells of level k_c
                (surrogate_metrics.interior_cells: all six neighbours fluid),
                pooled over members, mean over omega_x, omega_y, omega_z
  vort_tail_ratio  99th percentile of |omega| (same cells, pooled) of S over R
  spec_lsd      spanwise (y, periodic) spectral density of the fluctuations
                u' (own ensemble mean removed, then the line mean;
                compute_ae.line_spectra on the fully fluid y-lines only),
                E = E_u + E_v + E_w, averaged over lines and members, per
                level; log-spectral distance (dB) of E_S against E_R on 10
                log-spaced wavenumber bins per decade
                (compute_ae.log_spectral_distance_logk); mean over the 2 levels (nan levels without a fully fluid line are
                skipped)
  vortex_volume_ratio  Q = 0.5 (|Omega|^2 - |S|^2) (central differences) on
                every interior fluid cell; threshold Q* = the 92nd percentile
                of R's Q pooled over R's members; the fraction of S's cells
                (pooled over members) with Q > Q* over R's fraction (~0.08)

Scored for all members (generated, ae_recon vs real) and on the split halves
above (the same splits: real A vs B = the floor, a random half of generated
vs B, ae_recon of A vs B; R = half B, so Q* is half B's percentile). The
summary and the table use the split-half means.

Response to conditioning (`conditioning`): on `conditioning.samples`, draws
with constant histories over a sweep of inflow speeds (at the geometry's own
angle) and angles (at its own speed); bulk speed and mean direction
atan2(<v>, <u>) of each draw in the pedestrian level and an above-canopy
band, and the level-mean speed profile.

Outputs, in {results_dir}/fm_ensemble/:
  sample_XXXX.json  scalars (per source, per split-half arm, per size)
  sample_XXXX.nc    planes of mean / std / TKE, profiles, Reynolds stresses,
                    rank counts, two-point correlations, bulk values
  cond_XXXX.nc      the conditioning sweep
  state_XXXX.json   single-state scores (full ensembles, split halves)
  state_XXXX.nc     all members per source: histograms of u'/u_ref (shared
                    bins vel_edges) per level and component and of
                    omega_c H/u_ref at k_c (vort_edges), the spanwise
                    spectra E(k) per level, the CCDF of Q (H/u_ref)^2 on
                    the abscissae q (threshold Q* in attrs q_threshold_norm)
Draws and reconstructions are cached as .npy in `cache_dir` (scratch2, ~2-3 GB
per geometry) so the metrics can be rerun on the CPU; existing results are
skipped, so the run resumes per geometry.
"""

from __future__ import annotations

import json
import pathlib
import sys
import time
from typing import Any, Sequence

import hydra
import numpy as np
import xarray as xr
from compute_ae import (
    building_heights,
    distance_bins,
    gpu_lock,
    line_spectra,
    log_spectral_distance_logk,
    seen_in_training,
    set_decode_mode,
    wall_distance,
    write_json,
)
from compute_fm import weighted_w1
from neural_surrogates import generator_evaluation as ge
from omegaconf import DictConfig, OmegaConf

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "utils"))
sys.path.insert(0, str(REPO / "scripts" / "surrogate"))

import surrogate_metrics as sm  # noqa: E402

COMPONENTS = ("u", "v", "w")
VARIABLES = ("u", "v", "w", "speed")
SOURCES = ("real", "generated", "ae_recon")
ARMS = ("real", "generated", "ae_recon")  # split-half: A-half source vs real B
HEIGHT_BANDS = ("ground", "canopy", "above")
# Single-state metrics (stage state_metrics): the two levels, the vortex
# threshold percentile, the spectral band and the shared histogram bins
# (u'/u_ref; omega H/u_ref; CCDF abscissae of Q (H/u_ref)^2).
STATE_LEVELS = ("pedestrian", "canopy_top")
PEDESTRIAN_M = 2.0
Q_PERCENTILE = 92.0
VEL_EDGES = np.linspace(-1.5, 1.5, 601)
VORT_EDGES = np.linspace(-10.0, 10.0, 801)
Q_GRID = np.logspace(-3, 2, 201)


# ---------------------------------------------------------------------------
# Pure helpers (numpy only; unit-tested on synthetic fields)
# ---------------------------------------------------------------------------


def seed_for(*keys: int) -> int:
    """A seed that depends only on `keys` (the evaluation script's `_seed`)."""
    return int(np.random.SeedSequence([int(k) for k in keys]).generate_state(1)[0])


def speed(fields: np.ndarray) -> np.ndarray:
    """|U| of (N, 3, z, y, x) fields as (N, 1, z, y, x) float32."""
    out = np.zeros((fields.shape[0], 1, *fields.shape[2:]), dtype=np.float32)
    for c in range(3):
        out[:, 0] += fields[:, c].astype(np.float32) ** 2
    return np.sqrt(out, out=out)


def ensemble_moments(fields: np.ndarray, fluid: np.ndarray) -> dict[str, Any]:
    """ge.ensemble_moments (same dict: per-cell mean and ddof-1 variance over
    the samples at the fluid cells, C order) by two float64 passes over the
    members, without ge's slow (N, cells) boolean gather."""
    f = np.asarray(fields)
    m = np.asarray(fluid).astype(bool)
    n, c = f.shape[0], f.shape[1]
    mean = np.zeros((c, *m.shape))
    var = np.zeros((c, *m.shape))
    for k in range(n):
        mean += f[k]
    mean /= max(n, 1)
    for k in range(n):
        var += (f[k] - mean) ** 2
    var = var / (n - 1) if n > 1 else np.full_like(var, np.nan)
    return {
        "mean": mean[:, m],
        "var": var[:, m],
        "n": n,
        "z": np.nonzero(m)[0],
        "nz": m.shape[0],
    }


def moments4(fields: np.ndarray, spd: np.ndarray, fluid: np.ndarray) -> dict:
    """Ensemble moments of u, v, w and speed stacked to 4 rows."""
    a = ensemble_moments(fields, fluid)
    b = ensemble_moments(spd, fluid)
    return {
        **a,
        "mean": np.concatenate([a["mean"], b["mean"]]),
        "var": np.concatenate([a["var"], b["var"]]),
    }


def subset_moments(mom: dict, keep: np.ndarray) -> dict:
    """Moments restricted to the fluid cells `keep` (bool over the cells)."""
    return {
        **mom,
        "mean": mom["mean"][:, keep],
        "var": mom["var"][:, keep],
        "z": mom["z"][keep],
    }


def mean_rmse(src: dict, real: dict) -> np.ndarray:
    """(V + 1,) RMSE of the ensemble means per row, and over the first 3 (uvw)."""
    d2 = (src["mean"] - real["mean"]) ** 2
    per = np.sqrt(d2.mean(axis=1))
    return np.append(per, np.sqrt(d2[:3].mean()))


def spread_skill(src: dict, real: dict) -> np.ndarray:
    """(V + 1,) spread-skill ratio of ensemble S against every real member as
    truth, from the moments alone: mean_r (mu_S - y_r)^2 = (mu_S - mu_R)^2 +
    (n - 1)/n s_R^2 per cell; the last entry pools u, v, w."""
    m, n = src["n"], real["n"]
    spread2 = (m + 1) / m * src["var"].sum(axis=1)
    skill2 = ((src["mean"] - real["mean"]) ** 2 + (n - 1) / n * real["var"]).sum(axis=1)
    out = np.sqrt(spread2 / skill2)
    return np.append(out, np.sqrt(spread2[:3].sum() / skill2[:3].sum()))


def spread_stats(src: dict, real: dict) -> dict[str, np.ndarray]:
    """std ratio (V + 1: per row, uvw pooled) and std-map correlation (V)."""
    sp = ge.spread(src, real)
    total = np.sqrt(src["var"][:3].sum() / real["var"][:3].sum())
    return {"std_ratio": np.append(sp["ratio"], total), "std_corr": sp["map_corr"]}


def tke_cells(mom: dict) -> np.ndarray:
    """Per-cell ensemble TKE 0.5 sum_c s_c^2 over u, v, w."""
    return 0.5 * mom["var"][:3].sum(axis=0)


def flatness(counts: np.ndarray) -> dict[str, np.ndarray]:
    """Rank-histogram flatness over the last axis: ri = sum_k |p_k - 1/K|,
    outer = p_0 + p_{K-1} (flat: 0 and 2/K)."""
    c = np.asarray(counts, dtype=np.float64)
    k = c.shape[-1]
    with np.errstate(invalid="ignore", divide="ignore"):
        p = c / c.sum(axis=-1, keepdims=True)
    return {"ri": np.abs(p - 1.0 / k).sum(axis=-1), "outer": p[..., 0] + p[..., -1]}


def grouped_ranks(
    ensemble: np.ndarray,
    truth: np.ndarray,
    groups: np.ndarray,
    n_groups: int,
    bins: int,
    exclude_self: bool,
    seed: int,
) -> np.ndarray:
    """Rank counts (C, n_groups, bins) of ge.rank_histogram on the points of
    each group (`groups` (P,) labels; an empty group gives zeros)."""
    c = ensemble.shape[1]
    out = np.zeros((c, n_groups, bins))
    for g in range(n_groups):
        sel = groups == g
        if sel.any():
            out[:, g] = ge.rank_histogram(
                ensemble[:, :, sel], truth[:, :, sel], bins, exclude_self, seed
            )["counts"]
    return out


def grouped_crps(
    ensemble: np.ndarray,
    truth: np.ndarray,
    groups: np.ndarray,
    n_groups: int,
    exclude_self: bool,
) -> np.ndarray:
    """Fair CRPS (C, n_groups) on the points of each group (nan if empty)."""
    out = np.full((ensemble.shape[1], n_groups), np.nan)
    for g in range(n_groups):
        sel = groups == g
        if sel.any():
            out[:, g] = ge.fair_crps(
                ensemble[:, :, sel], truth[:, :, sel], exclude_self
            )
    return out


def height_band(z_m: np.ndarray, h_max: float, ground_m: float) -> np.ndarray:
    """0 ground (z <= ground_m), 1 canopy (ground_m < z <= h_max), 2 above."""
    z = np.asarray(z_m, dtype=float)
    return np.where(z <= ground_m, 0, np.where(z <= h_max, 1, 2))


def two_point_correlation(
    fluct: np.ndarray, fluid: np.ndarray, max_lag: int, axis: int
) -> np.ndarray:
    """Two-point correlation R(r) (C, max_lag + 1) of fluctuations `fluct`
    (N, C, ny, nx) on one level along `axis` (-1: x, -2: y), pooled over the
    samples and the cell pairs that are both fluid (no wrap-around):
    R(r) = sum a b / sqrt(sum a^2 sum b^2)."""
    m = np.asarray(fluid, dtype=bool)
    a = np.where(m, np.asarray(fluct, dtype=np.float64), 0.0)
    w = m.astype(np.float64)
    if axis in (-2, 0):
        a, w = np.swapaxes(a, -1, -2), w.T
    a = np.ascontiguousarray(a)
    a2 = a * a
    n_ax = w.shape[-1]
    out = np.full((a.shape[1], max_lag + 1), np.nan)
    for r in range(min(max_lag, n_ax - 1) + 1):
        num = np.einsum("ncyx,ncyx->c", a[..., : n_ax - r], a[..., r:])
        # each side's energy over the cells whose partner is fluid
        da = np.einsum("ncyx,yx->c", a2[..., : n_ax - r], w[:, r:])
        db = np.einsum("ncyx,yx->c", a2[..., r:], w[:, : n_ax - r])
        with np.errstate(invalid="ignore", divide="ignore"):
            out[:, r] = np.where(da * db > 0, num / np.sqrt(da * db), np.nan)
    return out


def integral_length(corr: np.ndarray, dx: float) -> np.ndarray:
    """Integral length scale (...,) = trapezoid integral of R(r) from r = 0 to
    its first zero crossing (or the last lag), in the units of `dx`."""
    c = np.atleast_2d(np.asarray(corr, dtype=np.float64))
    flat = c.reshape(-1, c.shape[-1])
    out = np.full(flat.shape[0], np.nan)
    for i, r in enumerate(flat):
        if not np.isfinite(r[0]):
            continue
        neg = np.flatnonzero(~(r > 0))
        end = neg[0] if neg.size else len(r)
        if end <= 1:
            out[i] = 0.0
            continue
        seg = r[:end]
        area = dx * (seg[:-1] + seg[1:]).sum() / 2.0
        if neg.size and np.isfinite(r[end]):  # add the piece to the zero crossing
            frac = r[end - 1] / (r[end - 1] - r[end])
            area += 0.5 * r[end - 1] * frac * dx
        out[i] = area
    return out.reshape(c.shape[:-1]) if np.ndim(corr) > 1 else out[:1].reshape(())


def bulk_values(
    fields: np.ndarray, fluid: np.ndarray, levels: Sequence[int]
) -> dict[str, np.ndarray]:
    """Per sample, over the fluid cells of `levels`: mean speed |U| and mean
    wind direction atan2(<v>, <u>) in degrees."""
    m = np.zeros_like(fluid, dtype=bool)
    m[list(levels)] = fluid[list(levels)]
    u = fields[:, 0][:, m].astype(np.float64)
    v = fields[:, 1][:, m].astype(np.float64)
    w = fields[:, 2][:, m].astype(np.float64)
    return {
        "speed": np.sqrt(u**2 + v**2 + w**2).mean(axis=1),
        "direction": np.degrees(np.arctan2(v.mean(axis=1), u.mean(axis=1))),
    }


def level_mean(values: np.ndarray, z: np.ndarray, nz: int) -> np.ndarray:
    """(C, nz) level means of per-cell values (C, cells); nan on empty levels."""
    count = np.bincount(z, minlength=nz).astype(np.float64)
    sums = np.stack([np.bincount(z, weights=v, minlength=nz) for v in values])
    with np.errstate(invalid="ignore", divide="ignore"):
        out = sums / count
    out[:, count == 0] = np.nan
    return out


def to_grid(values: np.ndarray, fluid: np.ndarray) -> np.ndarray:
    """(C, cells) fluid values back to (C, z, y, x), nan in buildings."""
    out = np.full((values.shape[0], *fluid.shape), np.nan, dtype=np.float32)
    out[:, fluid] = values
    return out


def summary_stats(values: Sequence[float]) -> dict[str, float]:
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return {
            "mean": float("nan"),
            "std": float("nan"),
            "min": float("nan"),
            "max": float("nan"),
            "n": 0,
        }
    return {
        "mean": float(v.mean()),
        "std": float(v.std()),
        "min": float(v.min()),
        "max": float(v.max()),
        "n": int(v.size),
    }


def to_native(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): to_native(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [to_native(v) for v in x]
    if isinstance(x, np.ndarray):
        return to_native(x.tolist())
    if isinstance(x, (np.floating, float)):
        return float(x)
    if isinstance(x, (np.integer, int)) and not isinstance(x, bool):
        return int(x)
    return x


def named(prefix: str, values: Any, names: Sequence[str]) -> dict[str, float]:
    return {f"{prefix}_{n}": float(v) for n, v in zip(names, np.asarray(values))}


# ---------------------------------------------------------------------------
# Metrics of one geometry (pure numpy, called on the cached stacks)
# ---------------------------------------------------------------------------


def evaluate_geometry(
    stacks: dict[str, np.ndarray],
    fluid: np.ndarray,
    spacing: tuple[float, float, float],
    ec: Any,
    seed: int,
) -> tuple[dict[str, Any], xr.Dataset]:
    """All scalars and the reduced arrays of one geometry. `stacks` maps
    real / generated / ae_recon to (N, 3, z, y, x); ae_recon[i] is real[i]
    through the autoencoder. `ec` is the `generator_ensemble` config."""
    nz = fluid.shape[0]
    dz, dy, dx = spacing
    z_m = (np.arange(nz) + 0.5) * dz
    real = stacks["real"]
    n = len(real)
    spd = {s: speed(f) for s, f in stacks.items()}
    mom = {s: moments4(stacks[s], spd[s], fluid) for s in stacks}
    names_v = list(VARIABLES)
    names_vt = names_v + ["uvw"]
    scal: dict[str, dict[str, float]] = {s: {} for s in SOURCES}

    # --- moments-based scalars (full fields)
    for s in ("generated", "ae_recon"):
        sp = spread_stats(mom[s], mom["real"])
        scal[s] |= named("mean_rmse", mean_rmse(mom[s], mom["real"]), names_vt)
        scal[s] |= named("std_ratio", sp["std_ratio"], names_vt)
        scal[s] |= named("std_corr", sp["std_corr"], names_v)
        scal[s] |= named("ssr", spread_skill(mom[s], mom["real"]), names_vt)
        k_s, k_r = tke_cells(mom[s]), tke_cells(mom["real"])
        scal[s]["tke_ratio"] = float(k_s.sum() / k_r.sum())
        scal[s]["tke_corr"] = float(np.corrcoef(k_s, k_r)[0, 1])
    # Leave-one-out uDALES: mean_r (mu_{-r} - y_r)^2 = n/(n-1) s^2, so its SSR
    # is 1 by construction; recorded for completeness.
    scal["real"]["n_members"] = n
    scal["generated"]["n_members"] = len(stacks["generated"])
    scal["ae_recon"]["n_members"] = len(stacks["ae_recon"])

    # --- points: CRPS and rank histograms, overall / height band / wall bin
    varying = fluid.copy()
    varying[fluid] = (mom["real"]["var"] > 0).all(axis=0)
    points = ge.select_points(varying, int(ec.num_points), seed)
    pz = np.unravel_index(points, fluid.shape)[0]
    heights = building_heights(fluid, dz)
    h_max = heights["max_building_height_m"]
    band = height_band(z_m[pz], h_max, float(ec.ground_band_m))
    edges = np.asarray(list(ec.wall_distance_edges_m) + [np.inf], dtype=float)
    wall = wall_distance(fluid, spacing).ravel()[points]
    wbin = distance_bins(wall, edges)
    values = {
        s: np.concatenate(
            [ge.point_values(stacks[s], points), ge.point_values(spd[s], points)],
            axis=1,
        )
        for s in stacks
    }
    bins = int(ec.rank_bins)
    paired = {"real": True, "generated": False, "ae_recon": True}
    rank_all, rank_band, rank_wall, crps_band = {}, {}, {}, {}
    zeros = np.zeros(len(points), dtype=int)
    for s in SOURCES:
        ens = values[s]
        rank_all[s] = grouped_ranks(
            ens, values["real"], zeros, 1, bins, paired[s], seed
        )[:, 0]
        rank_band[s] = grouped_ranks(
            ens, values["real"], band, 3, bins, paired[s], seed
        )
        rank_wall[s] = grouped_ranks(
            ens, values["real"], wbin, len(edges) - 1, bins, paired[s], seed
        )
        crps_band[s] = grouped_crps(ens, values["real"], band, 3, paired[s])
        crps = ge.fair_crps(ens, values["real"], exclude_self=paired[s])
        flat = flatness(rank_all[s])
        scal[s] |= named("crps", crps, names_v)
        scal[s]["crps_uvw"] = float(crps[:3].mean())
        scal[s] |= named("rank_ri", flat["ri"], names_v)
        scal[s] |= named("rank_outer", flat["outer"], names_v)
        expected = rank_all[s].sum(axis=1, keepdims=True) / bins
        chi2 = ((rank_all[s] - expected) ** 2 / expected).sum(axis=1) / bins
        scal[s] |= named("rank_chi2", chi2, names_v)
    for s in ("generated", "ae_recon"):
        for v in names_v + ["uvw"]:
            scal[s][f"crps_ratio_{v}"] = (
                scal[s][f"crps_{v}"] / scal["real"][f"crps_{v}"]
            )

    # --- energy distance of the whole fields (u, v, w)
    order = list(SOURCES)
    offsets = np.cumsum([0] + [len(stacks[s]) for s in order])
    index = {s: np.arange(offsets[i], offsets[i + 1]) for i, s in enumerate(order)}
    dist = ge.rms_distances([stacks[s] for s in order], fluid)
    for s in ("generated", "ae_recon"):
        ed = ge.energy_distance(dist, index[s], index["real"], paired=paired[s])
        scal[s]["energy_distance"] = ed["energy_distance"]
        scal[s]["energy_distance_rel"] = ed["relative"]
        own = dist[np.ix_(index[s], index[s])]
        scal[s]["diversity_ratio"] = float(
            own.sum() / (len(own) * (len(own) - 1))
        ) / float(dist[np.ix_(index["real"], index["real"])].sum() / (n * (n - 1)))

    # --- split halves and convergence with ensemble size
    rng = np.random.default_rng(seed)
    pick = np.random.default_rng([seed, 1])
    half = n // 2
    # Nominal sizes; one above the half size (32 with 63 members) runs at the half.
    sizes = [
        int(m)
        for m in ec.ensemble_sizes
        if min(int(m), half) == int(m) or int(m) == half + 1
    ]
    keys = (
        "mean_rmse_uvw",
        "std_ratio_uvw",
        "std_corr_speed",
        "ssr_uvw",
        "crps_uvw",
        "energy_distance_rel",
    )
    halves: dict[str, list[dict[str, float]]] = {a: [] for a in ARMS}
    conv: dict[str, dict[int, list[dict[str, float]]]] = {
        a: {m: [] for m in sizes} for a in ("real", "generated")
    }

    def arm_metrics(src: str, x: np.ndarray, b: np.ndarray) -> dict[str, float]:
        xm = moments4(stacks[src][x], spd[src][x], fluid)
        bm = moments4(real[b], spd["real"][b], fluid)
        sp = spread_stats(xm, bm)
        ed = ge.energy_distance(dist, index[src][x], index["real"][b])
        crps = ge.fair_crps(values[src][x], values["real"][b])
        return {
            "mean_rmse_uvw": float(mean_rmse(xm, bm)[-1]),
            "std_ratio_uvw": float(sp["std_ratio"][-1]),
            "std_corr_speed": float(sp["std_corr"][3]),
            "ssr_uvw": float(spread_skill(xm, bm)[-1]),
            "crps_uvw": float(crps[:3].mean()),
            "energy_distance_rel": float(ed["relative"]),
        }

    for _ in range(int(ec.num_splits)):
        perm = rng.permutation(n)
        a, b = np.sort(perm[:half]), np.sort(perm[half : 2 * half])
        g = pick.permutation(len(stacks["generated"]))
        halves["real"].append(arm_metrics("real", a, b))
        halves["generated"].append(arm_metrics("generated", np.sort(g[:half]), b))
        halves["ae_recon"].append(arm_metrics("ae_recon", a, b))
        sub_a = pick.permutation(a)
        for m in sizes:
            conv["real"][m].append(
                halves["real"][-1]
                if m >= half
                else arm_metrics("real", np.sort(sub_a[:m]), b)
            )
            conv["generated"][m].append(
                halves["generated"][-1]
                if m >= half
                else arm_metrics("generated", np.sort(g[:m]), b)
            )
    split_half = {
        a: {k: summary_stats([h[k] for h in halves[a]]) for k in keys} for a in ARMS
    }
    convergence = {
        a: {
            str(m): {k: summary_stats([h[k] for h in conv[a][m]]) for k in keys}
            for m in sizes
        }
        for a in conv
    }

    # --- TKE, Reynolds stresses, profiles
    prof = {}
    for s in SOURCES:
        mo = mom[s]
        prof[f"{s}.mean"] = level_mean(mo["mean"], mo["z"], nz)
        prof[f"{s}.std"] = np.sqrt(level_mean(mo["var"], mo["z"], nz))
        prof[f"{s}.tke"] = level_mean(tke_cells(mo)[None], mo["z"], nz)[0]
        prof[f"{s}.reynolds"] = ge.reynolds_stresses(stacks[s], fluid)["profile"]
    for s in ("generated", "ae_recon"):
        prof[f"{s}.std_ratio"] = ge.spread(mom[s], mom["real"])["ratio_profile"]

    # --- two-point correlations of the ensemble fluctuations
    lev_corr = [int(np.argmin(np.abs(z_m - h))) for h in ec.correlation_heights_m]
    lag = int(ec.correlation_max_lag_cells)
    corr = np.full((len(SOURCES), 3, len(lev_corr), 2, lag + 1), np.nan)
    for i, s in enumerate(SOURCES):
        mean_grid = to_grid(mom[s]["mean"][:3], fluid)
        for j, k in enumerate(lev_corr):
            fl = stacks[s][:, :, k] - np.nan_to_num(mean_grid[:, k])[None]
            for d, ax in enumerate((-1, -2)):
                corr[i, :, j, d] = two_point_correlation(fl, fluid[k], lag, ax)
    lengths = integral_length(corr, dx)  # (source, comp, level, dir)
    for i, s in enumerate(("generated", "ae_recon")):
        with np.errstate(invalid="ignore", divide="ignore"):
            ratio = lengths[SOURCES.index(s)] / lengths[0]
        scal[s]["length_ratio"] = float(np.nanmean(ratio))
        scal[s]["length_ratio_x"] = float(np.nanmean(ratio[..., 0]))
        scal[s]["length_ratio_y"] = float(np.nanmean(ratio[..., 1]))

    # --- planes: horizontal levels and the x-z plane through the tallest building
    levels = [int(np.argmin(np.abs(z_m - h))) for h in ec.heights_m]
    col_h = (~fluid).sum(axis=0)
    y_tall, x_tall = np.unravel_index(int(np.argmax(col_h)), col_h.shape)
    grids = {}
    for s in SOURCES:
        mean_g = to_grid(mom[s]["mean"], fluid)
        std_g = np.sqrt(np.maximum(to_grid(mom[s]["var"], fluid), 0))
        tke_g = to_grid(tke_cells(mom[s])[None], fluid)[0]
        stat = np.stack([mean_g, std_g])  # (2, V, z, y, x)
        grids[s] = (stat, tke_g)
    plane_h = np.stack(
        [np.stack([grids[s][0][:, :, k] for k in levels], axis=2) for s in SOURCES]
    )  # (S, 2, V, L, y, x)
    tke_h = np.stack([np.stack([grids[s][1][k] for k in levels]) for s in SOURCES])
    plane_xz = np.stack([grids[s][0][:, :, :, y_tall] for s in SOURCES])  # (S,2,V,z,x)
    tke_xz = np.stack([grids[s][1][:, y_tall] for s in SOURCES])

    # --- bulk values per member (the conditioning figure's reference points)
    ped = [0]
    above = [k for k in range(nz) if ec.above_band_m[0] <= z_m[k] <= ec.above_band_m[1]]
    bulk = {
        s: {
            "ped": bulk_values(stacks[s], fluid, ped),
            "above": bulk_values(stacks[s], fluid, above),
        }
        for s in stacks
    }

    def pad(x: np.ndarray, size: int) -> np.ndarray:
        out = np.full(size, np.nan)
        out[: len(x)] = x
        return out

    size = max(len(stacks[s]) for s in SOURCES)
    ds = xr.Dataset(
        {
            "plane_h": (
                ("source", "stat", "var", "height", "y", "x"),
                plane_h.astype(np.float32),
            ),
            "tke_h": (("source", "height", "y", "x"), tke_h.astype(np.float32)),
            "plane_xz": (
                ("source", "stat", "var", "z", "x"),
                plane_xz.astype(np.float32),
            ),
            "tke_xz": (("source", "z", "x"), tke_xz.astype(np.float32)),
            "fluid_h": (("height", "y", "x"), fluid[levels]),
            "fluid_xz": (("z", "x"), fluid[:, y_tall]),
            "profile_mean": (
                ("source", "var", "z"),
                np.stack([prof[f"{s}.mean"] for s in SOURCES]),
            ),
            "profile_std": (
                ("source", "var", "z"),
                np.stack([prof[f"{s}.std"] for s in SOURCES]),
            ),
            "profile_tke": (
                ("source", "z"),
                np.stack([prof[f"{s}.tke"] for s in SOURCES]),
            ),
            "profile_reynolds": (
                ("source", "ci", "cj", "z"),
                np.stack([prof[f"{s}.reynolds"] for s in SOURCES]),
            ),
            "profile_std_ratio": (
                ("model", "var", "z"),
                np.stack([prof[f"{s}.std_ratio"] for s in ("generated", "ae_recon")]),
            ),
            "rank_all": (
                ("source", "var", "bin"),
                np.stack([rank_all[s] for s in SOURCES]),
            ),
            "rank_band": (
                ("source", "var", "band", "bin"),
                np.stack([rank_band[s] for s in SOURCES]),
            ),
            "rank_wall": (
                ("source", "var", "wall_bin", "bin"),
                np.stack([rank_wall[s] for s in SOURCES]),
            ),
            "crps_band": (
                ("source", "var", "band"),
                np.stack([crps_band[s] for s in SOURCES]),
            ),
            "points_band": (("band",), np.bincount(band, minlength=3)),
            "points_wall": (("wall_bin",), np.bincount(wbin, minlength=len(edges) - 1)),
            "corr": (("source", "comp", "corr_level", "direction", "lag"), corr),
            "integral_length": (("source", "comp", "corr_level", "direction"), lengths),
            "bulk_speed": (
                ("source", "band_bulk", "member"),
                np.stack(
                    [
                        [pad(bulk[s][b]["speed"], size) for b in ("ped", "above")]
                        for s in SOURCES
                    ]
                ),
            ),
            "bulk_direction": (
                ("source", "band_bulk", "member"),
                np.stack(
                    [
                        [pad(bulk[s][b]["direction"], size) for b in ("ped", "above")]
                        for s in SOURCES
                    ]
                ),
            ),
        },
        coords={
            "source": list(SOURCES),
            "model": ["generated", "ae_recon"],
            "stat": ["mean", "std"],
            "var": names_v,
            "comp": list(COMPONENTS),
            "ci": list(COMPONENTS),
            "cj": list(COMPONENTS),
            "height": [float(z_m[k]) for k in levels],
            "z": z_m,
            "y": (np.arange(fluid.shape[1]) + 0.5) * dy,
            "x": (np.arange(fluid.shape[2]) + 0.5) * dx,
            "band": list(HEIGHT_BANDS),
            "band_bulk": ["pedestrian", "above"],
            "wall_bin": [
                f"{edges[i]:g}-{edges[i + 1]:g}" for i in range(len(edges) - 1)
            ],
            "bin": np.arange(bins),
            "corr_level": [float(z_m[k]) for k in lev_corr],
            "direction": ["x", "y"],
            "lag": np.arange(lag + 1) * dx,
            "member": np.arange(size),
        },
        attrs={
            "y_xz_m": float((y_tall + 0.5) * dy),
            "x_tallest_m": float((x_tall + 0.5) * dx),
        },
    )
    result = {
        "scalars": scal,
        "split_half": split_half,
        "convergence": convergence,
        "heights": heights,
        "num_points": int(len(points)),
        "zero_variance_cells": int(fluid.sum() - varying.sum()),
        "above_levels_m": [float(z_m[k]) for k in above],
    }
    return result, ds


# ---------------------------------------------------------------------------
# Single-state distributions and spectra (stage state_metrics)
# ---------------------------------------------------------------------------


def q_criterion(field: np.ndarray, spacing: tuple[float, float, float]) -> np.ndarray:
    """Q = 0.5 (|Omega|^2 - |S|^2) = -0.5 sum_ij A_ij A_ji [1/s^2] of one
    (3, z, y, x) (u, v, w) field, A_ij = du_i/dx_j by the central differences
    of sm.vorticity (only meaningful on sm.interior_cells)."""
    grad = [np.gradient(field[i], *spacing) for i in range(3)]  # d/d(z, y, x)
    a = [[grad[i][2 - j] for j in range(3)] for i in range(3)]  # j: x, y, z
    q = np.zeros(field.shape[1:], dtype=np.float64)
    for i in range(3):
        for j in range(3):
            q += a[i][j] * a[j][i]
    return (-0.5 * q).astype(np.float32)


def state_fields(
    fields: np.ndarray,
    levels: Sequence[int],
    k_c: int,
    interior: np.ndarray,
    spacing: tuple[float, float, float],
) -> dict[str, np.ndarray]:
    """Per member of (N, 3, z, y, x) `fields`: the velocity planes on `levels`
    (N, 3, L, y, x), the vorticity on the interior cells of level k_c
    (N, 3, P) and Q on every interior cell (N, I), float32."""
    slab = fields[:, :, k_c - 1 : k_c + 2]
    vort = sm.vorticity(slab, spacing)[:, :, 1][:, :, interior[k_c]]
    cells = np.flatnonzero(interior)
    q = np.stack([np.take(q_criterion(f, spacing), cells) for f in fields])
    return {
        "planes": np.ascontiguousarray(fields[:, :, list(levels)]),
        "vort": vort.astype(np.float32),
        "q": q,
    }


def fluctuations(planes: np.ndarray, fluid_l: np.ndarray, level: int) -> np.ndarray:
    """(N, 3, cells) fluctuations about the members' own per-cell mean on the
    fluid cells of plane `level` of (N, 3, L, y, x) planes."""
    x = planes[:, :, level][:, :, fluid_l].astype(np.float64)
    return x - x.mean(axis=0, keepdims=True)


def spanwise_spectrum(
    planes: np.ndarray, fluid_l: np.ndarray, level: int, dy: float
) -> tuple[np.ndarray, np.ndarray, int]:
    """k and the spanwise (y) spectral density of the fluctuations about the
    members' own mean, E_u + E_v + E_w, averaged over the members and the
    fully fluid y-lines of plane `level` (compute_ae.line_spectra)."""
    x = planes[:, :, level].astype(np.float64)
    x = x - x.mean(axis=0, keepdims=True)
    n = len(x)
    k, power, lines = line_spectra(
        x.reshape(n * 3, 1, *x.shape[-2:]), fluid_l[None], np.array([0]), "y", dy
    )
    return k, power.sum(axis=0) / max(n * lines, 1), lines


def state_arm(
    src: dict[str, np.ndarray],
    ref: dict[str, np.ndarray],
    fluid_l: np.ndarray,
    dy: float,
    u_ref: float,
    h: float,
) -> dict[str, float]:
    """Single-state scores of source members `src` against reference members
    `ref` (state_fields of each, already restricted to the arm's members)."""
    out: dict[str, float] = {}
    w1_vel, lsd = [], []
    for li, name in enumerate(STATE_LEVELS):
        fs = fluctuations(src["planes"], fluid_l[li], li) / u_ref
        fr = fluctuations(ref["planes"], fluid_l[li], li) / u_ref
        w1 = [weighted_w1(fs[:, c], fr[:, c]) for c in range(3)]
        out |= named(f"pdf_w1_vel_{name}", w1, COMPONENTS)
        out[f"pdf_w1_vel_{name}"] = float(np.mean(w1))
        w1_vel += w1
        k, e_s, lines = spanwise_spectrum(src["planes"], fluid_l[li], li, dy)
        _, e_r, _ = spanwise_spectrum(ref["planes"], fluid_l[li], li, dy)
        out[f"spec_lsd_{name}"] = (
            float(log_spectral_distance_logk(k, e_s, e_r)[0]) if lines else float("nan")
        )
        lsd.append(out[f"spec_lsd_{name}"])
    out["pdf_w1_vel"] = float(np.mean(w1_vel))
    out["spec_lsd"] = float(np.nanmean(lsd)) if np.isfinite(lsd).any() else float("nan")
    scale = h / u_ref
    w1 = [
        weighted_w1(src["vort"][:, c] * scale, ref["vort"][:, c] * scale)
        for c in range(3)
    ]
    out |= named("pdf_w1_vort", w1, ("x", "y", "z"))
    out["pdf_w1_vort"] = float(np.mean(w1))
    mag_s = np.sqrt((src["vort"].astype(np.float64) ** 2).sum(axis=1))
    mag_r = np.sqrt((ref["vort"].astype(np.float64) ** 2).sum(axis=1))
    out["vort_tail_ratio"] = float(np.percentile(mag_s, 99) / np.percentile(mag_r, 99))
    thr = float(np.percentile(ref["q"], Q_PERCENTILE))
    frac_s, frac_r = float((src["q"] > thr).mean()), float((ref["q"] > thr).mean())
    out |= {
        "vortex_frac": frac_s,
        "vortex_frac_ref": frac_r,
        "vortex_volume_ratio": frac_s / frac_r,
        "q_threshold_norm": thr * scale**2,
    }
    return out


def evaluate_states(
    stacks: dict[str, np.ndarray],
    fluid: np.ndarray,
    spacing: tuple[float, float, float],
    u_ref: float,
    ec: Any,
    seed: int,
) -> tuple[dict[str, Any], xr.Dataset]:
    """Single-state distributions and spectra of one geometry: scores of all
    members (generated, ae_recon vs real), of the split halves (the same
    splits as evaluate_geometry: real A vs B, a random half of generated vs
    B, ae_recon of A vs B) and the pooled histograms, spectra and Q CCDFs of
    the figure. `u_ref` is the inflow speed (m/s)."""
    dz, dy, _ = spacing
    nz = fluid.shape[0]
    z_m = (np.arange(nz) + 0.5) * dz
    k_c = sm.canopy_level(fluid)
    h = sm.mean_building_height(fluid, dz)
    levels = [int(np.argmin(np.abs(z_m - PEDESTRIAN_M))), k_c]
    fluid_l = fluid[levels]
    interior = sm.interior_cells(fluid)
    st = {s: state_fields(stacks[s], levels, k_c, interior, spacing) for s in SOURCES}

    def sub(s: str, idx: np.ndarray) -> dict[str, np.ndarray]:
        return {k: v[idx] for k, v in st[s].items()}

    n = len(stacks["real"])
    full = {
        s: state_arm(st[s], st["real"], fluid_l, dy, u_ref, h)
        for s in ("generated", "ae_recon")
    }

    # The splits of evaluate_geometry (same generators, same draws).
    rng = np.random.default_rng(seed)
    pick = np.random.default_rng([seed, 1])
    half = n // 2
    halves: dict[str, list[dict[str, float]]] = {a: [] for a in ARMS}
    for _ in range(int(ec.num_splits)):
        perm = rng.permutation(n)
        a, b = np.sort(perm[:half]), np.sort(perm[half : 2 * half])
        g = pick.permutation(len(stacks["generated"]))
        pick.permutation(a)  # evaluate_geometry's convergence subset
        rb = sub("real", b)
        halves["real"].append(state_arm(sub("real", a), rb, fluid_l, dy, u_ref, h))
        halves["generated"].append(
            state_arm(sub("generated", np.sort(g[:half])), rb, fluid_l, dy, u_ref, h)
        )
        halves["ae_recon"].append(
            state_arm(sub("ae_recon", a), rb, fluid_l, dy, u_ref, h)
        )
    split_half = {
        a: {k: summary_stats([x[k] for x in halves[a]]) for k in halves[a][0]}
        for a in ARMS
    }

    # --- figure data: all members of each source
    scale = h / u_ref
    hist_vel = np.zeros((len(SOURCES), len(levels), 3, len(VEL_EDGES) - 1))
    hist_vort = np.zeros((len(SOURCES), 3, len(VORT_EDGES) - 1))
    ccdf = np.zeros((len(SOURCES), len(Q_GRID)))
    spectra, lines = [], []
    for i, s in enumerate(SOURCES):
        sp = []
        for li in range(len(levels)):
            f = fluctuations(st[s]["planes"], fluid_l[li], li) / u_ref
            for c in range(3):
                hist_vel[i, li, c] = np.histogram(f[:, c], VEL_EDGES)[0]
            k, e, nl = spanwise_spectrum(st[s]["planes"], fluid_l[li], li, dy)
            sp.append(e)
            lines.append(nl)
        spectra.append(sp)
        for c in range(3):
            hist_vort[i, c] = np.histogram(st[s]["vort"][:, c] * scale, VORT_EDGES)[0]
        q = np.sort(st[s]["q"].ravel()) * scale**2
        ccdf[i] = 1.0 - np.searchsorted(q, Q_GRID, side="right") / q.size
    thr = float(np.percentile(st["real"]["q"], Q_PERCENTILE)) * scale**2
    ds = xr.Dataset(
        {
            "hist_vel": (("source", "level", "comp", "vel_bin"), hist_vel),
            "hist_vort": (("source", "vort_comp", "vort_bin"), hist_vort),
            "spectrum": (("source", "level", "k"), np.asarray(spectra)),
            "q_ccdf": (("source", "q"), ccdf),
            "vel_edges": (("vel_edge",), VEL_EDGES),
            "vort_edges": (("vort_edge",), VORT_EDGES),
        },
        coords={
            "source": list(SOURCES),
            "level": list(STATE_LEVELS),
            "z_level": (("level",), [float(z_m[k]) for k in levels]),
            "comp": list(COMPONENTS),
            "vort_comp": ["x", "y", "z"],
            "k": k,
            "q": Q_GRID,
        },
        attrs={
            "u_ref": u_ref,
            "H": h,
            "k_c": k_c,
            "z_c": float(z_m[k_c]),
            "q_threshold_norm": thr,
            "q_percentile": Q_PERCENTILE,
            "lines_ped": lines[0],
            "lines_canopy_top": lines[1],
            "interior_cells": int(interior.sum()),
            "vort_cells": int(interior[k_c].sum()),
        },
    )
    result = {
        "full": full,
        "split_half": split_half,
        "u_ref": u_ref,
        "H": h,
        "k_c": k_c,
        "levels_m": [float(z_m[k]) for k in levels],
        "spectral_lines": {name: lines[i] for i, name in enumerate(STATE_LEVELS)},
    }
    return result, ds


# ---------------------------------------------------------------------------
# Model evaluation
# ---------------------------------------------------------------------------


def _paths(cfg: DictConfig, sample: int) -> dict[str, pathlib.Path]:
    out = REPO / cfg.results_dir / "fm_ensemble"
    cache = pathlib.Path(cfg.generator_ensemble.cache_dir)
    key = f"sample_{sample:04d}"
    return {
        "json": out / f"{key}.json",
        "nc": out / f"{key}.nc",
        "cond": out / f"cond_{sample:04d}.nc",
        "state_json": out / f"state_{sample:04d}.json",
        "state_nc": out / f"state_{sample:04d}.nc",
        "generated": cache / f"{key}_generated.npy",
        "ae_recon": cache / f"{key}_ae_recon.npy",
    }


def _histories(base: Any, values: Sequence[float], which: int) -> Any:
    """Constant histories (len(values), Hp, P) from `base` (Hp, P), with
    parameter column `which` set to each value."""
    out = base[-1:].expand(len(values), base.shape[0], base.shape[1]).clone()
    for i, v in enumerate(values):
        out[i, :, which] = float(v)
    return out


def run(cfg: DictConfig) -> None:
    import torch
    from eval_common import (
        ae_reconstruct,
        device,
        generator_samples,
        grid_spacing,
        load_latent_generator,
        open_dataset,
        read_states,
    )
    from evaluate_latent_generator_ensemble import _members

    ec = cfg.generator_ensemble
    stages = set(ec.stages)
    dev = device(cfg.device)
    out = REPO / cfg.results_dir / "fm_ensemble"
    out.mkdir(parents=True, exist_ok=True)
    pathlib.Path(ec.cache_dir).mkdir(parents=True, exist_ok=True)
    ensemble_dir = REPO / ec.ensemble_dir
    made = OmegaConf.load(ensemble_dir / "config.yaml").data.seed_ensemble
    seed = int(cfg.seed)
    lock = None if ec.gpu_lock is None else str(REPO / ec.gpu_lock)

    model, train_cfg = load_latent_generator(REPO / ec.model_dir, torch.device("cpu"))
    set_decode_mode(model, ec.get("decode_spatial_mode"))
    model.eval()
    data = open_dataset(train_cfg, str(REPO / cfg.data_dir), str(made.split))
    traj_of = {int(p.stem.split("_")[-1]): i for i, p in enumerate(data._state_files)}
    samples = (
        sorted(int(p.name.split("_")[-1]) for p in ensemble_dir.glob("state/sample_*"))
        if ec.samples is None
        else [int(s) for s in ec.samples]
    )
    steps = int(ec.num_steps or train_cfg.generator.sampling.num_steps)
    seen = seen_in_training(REPO / cfg.data_dir)
    params = list(model.param_names)
    batch = int(ec.batch_size)
    cond_samples = {int(s) for s in ec.conditioning.samples}

    def generate(traj: int, hist: Any, noise: Any) -> np.ndarray:
        return generator_samples(
            model,
            hist,
            data,
            traj,
            0,
            steps,
            batch,
            dev,
            sampler=str(ec.sampler),
            noise=noise,
        )

    meta_rows = {}
    for sample in samples:
        traj = traj_of[sample]
        p = _paths(cfg, sample)
        fluid = data.geometry_for(traj).numpy().astype(bool)
        hist = data.params_hist_for(traj, 0)
        member_paths, name = _members(ensemble_dir, sample, data, traj)
        shape = (model.state_latent_dim, *model.latent_grid_for(fluid.shape))
        noise = torch.stack(
            [
                torch.randn(
                    shape,
                    generator=torch.Generator().manual_seed(seed_for(seed, sample, k)),
                )
                for k in range(int(ec.num_draws))
            ]
        )
        need_gen = "generate" in stages and not (
            p["generated"].exists() and p["ae_recon"].exists()
        )
        need_cond = (
            "conditioning" in stages
            and sample in cond_samples
            and not p["cond"].exists()
        )
        real = None
        if need_gen or need_cond:
            if need_gen:
                real = np.concatenate(
                    [read_states(m, data.state_vars) for m in member_paths]
                )
            t0 = time.perf_counter()
            with gpu_lock(lock):
                model.to(dev)
                t_lock = time.perf_counter()
                if need_gen:
                    gen = generate(
                        traj, hist.unsqueeze(0).expand(len(noise), -1, -1), noise
                    )
                    t_gen = time.perf_counter() - t_lock
                    rec = ae_reconstruct(model, real, data, traj, batch, dev)
                    np.save(p["generated"], gen.astype(np.float32))
                    np.save(p["ae_recon"], rec.astype(np.float32))
                    meta_rows[sample] = {
                        "seconds_generate": t_gen,
                        "seconds_per_draw": t_gen / len(noise),
                    }
                    del gen, rec
                if need_cond:
                    _conditioning(
                        cfg,
                        p["cond"],
                        sample,
                        traj,
                        hist,
                        params,
                        noise,
                        fluid,
                        generate,
                        grid_spacing(data, traj),
                    )
                model.to("cpu")
                torch.cuda.empty_cache()
            print(
                f"sample {sample}: GPU stage {time.perf_counter() - t0:.0f} s "
                f"(lock wait {t_lock - t0:.0f} s)",
                flush=True,
            )

        if "metrics" in stages and not (p["json"].exists() and p["nc"].exists()):
            if real is None:
                real = np.concatenate(
                    [read_states(m, data.state_vars) for m in member_paths]
                )
            stacks = {
                "real": real,
                "generated": np.load(p["generated"]),
                "ae_recon": np.load(p["ae_recon"]),
            }
            t0 = time.perf_counter()
            result, ds = evaluate_geometry(
                stacks, fluid, grid_spacing(data, traj), ec, seed_for(seed, sample)
            )
            with xr.open_dataset(member_paths[0]) as m0:
                spinup = float(m0.attrs.get("spinup_time_s", np.nan))
            result |= {
                "sample": sample,
                "traj": traj,
                "geometry": name,
                "seen_in_training": name in seen,
                "grid": list(fluid.shape),
                "spinup_time_s": spinup,
                "conditioning": {
                    "params": params,
                    "history_rows": hist.tolist(),
                    "constant_history": bool((hist == hist[-1]).all()),
                },
                "sampler": str(ec.sampler),
                "num_steps": steps,
                "seconds_metrics": time.perf_counter() - t0,
                **meta_rows.get(sample, {}),
            }
            comp = {"zlib": True, "complevel": 4}
            ds.to_netcdf(p["nc"], encoding={v: comp for v in ds.data_vars})
            write_json(to_native(result), p["json"])
            g = result["scalars"]["generated"]
            print(
                f"sample {sample} ({name}): mean RMSE {g['mean_rmse_uvw']:.3f}, std ratio "
                f"{g['std_ratio_uvw']:.3f}, SSR {g['ssr_uvw']:.3f}, CRPS ratio "
                f"{g['crps_ratio_uvw']:.3f}, ED rel {g['energy_distance_rel']:.4f} "
                f"({result['seconds_metrics']:.0f} s)",
                flush=True,
            )
            del stacks, real
            real = None

        if "state_metrics" in stages and not (
            p["state_json"].exists() and p["state_nc"].exists()
        ):
            if real is None:
                real = np.concatenate(
                    [read_states(m, data.state_vars) for m in member_paths]
                )
            stacks = {
                "real": real,
                "generated": np.load(p["generated"]),
                "ae_recon": np.load(p["ae_recon"]),
            }
            t0 = time.perf_counter()
            u_ref = float(hist[-1, params.index("velocity_magnitude")])
            result, ds = evaluate_states(
                stacks,
                fluid,
                grid_spacing(data, traj),
                u_ref,
                ec,
                seed_for(seed, sample),
            )
            result |= {
                "sample": sample,
                "geometry": name,
                "seen_in_training": name in seen,
                "seconds": time.perf_counter() - t0,
            }
            comp = {"zlib": True, "complevel": 4}
            ds.to_netcdf(p["state_nc"], encoding={v: comp for v in ds.data_vars})
            write_json(to_native(result), p["state_json"])
            sh = {
                a: {k: v["mean"] for k, v in result["split_half"][a].items()}
                for a in ARMS
            }
            print(
                f"sample {sample} ({name}) state metrics, split-half real / gen / ae: "
                + "; ".join(
                    f"{k} " + " / ".join(f"{sh[a][k]:.3f}" for a in ARMS)
                    for k in STATE_KEYS
                )
                + f" ({result['seconds']:.0f} s)",
                flush=True,
            )
            del stacks, real
            real = None
    if "summarize" in stages:
        summary = summarize(out)
        write_json(summary, out / "summary.json")
        print(f"summary.json: {summary['n']}")
    print(f"Saved results in {out}")


STATE_KEYS = (
    "pdf_w1_vel",
    "pdf_w1_vort",
    "vort_tail_ratio",
    "spec_lsd",
    "vortex_volume_ratio",
)
SUMMARY_SOURCES = {
    "udales": "real",
    "generator": "generated",
    "autoencoder": "ae_recon",
}


def per_geometry_summary(r: dict[str, Any]) -> dict[str, dict[str, float]]:
    """The summary quantities of one geometry's result (sample_XXXX.json).

    rmse_mu_half: split-half RMSE of the ensemble mean (31/32 vs 31/32);
    bias_mu: sqrt(max(rmse_mu_half^2 - floor^2, 0)), floor = the uDALES
    half-vs-half value; rho_tke: summed ensemble variance (u, v, w) of the
    source over uDALES (all members; uDALES: half vs half); ssr: spread-skill
    ratio (all members; uDALES: half vs half); ri_speed: rank-histogram
    reliability index of |U| (uDALES: leave-one-out); crps_ratio: fair CRPS
    over the uDALES leave-one-out CRPS (all members); ed: relative energy
    distance at matched half size (uDALES: the half-vs-half floor, clipped at 0);
    r_sigma: correlation of the |U| ensemble-std maps at matched half size;
    ell_ratio: integral-length ratio (all members; not for uDALES).
    From state_XXXX.json (stage state_metrics), at matched half size (uDALES:
    half vs half): pdf_w1_vel, pdf_w1_vort, vort_tail_ratio, spec_lsd,
    vortex_volume_ratio (definitions in the module docstring).
    """
    half = r["split_half"]
    floor = half["real"]["mean_rmse_uvw"]["mean"]
    out = {}
    for name, src in SUMMARY_SOURCES.items():
        sc = r["scalars"][src]
        rmse = half[src]["mean_rmse_uvw"]["mean"]
        row = {
            "rmse_mu_half": rmse,
            "bias_mu": float(np.sqrt(max(rmse**2 - floor**2, 0.0))),
            "ed": max(half[src]["energy_distance_rel"]["mean"], 0.0),
            "r_sigma": half[src]["std_corr_speed"]["mean"],
        }
        if src != "real":
            row["ell_ratio"] = sc["length_ratio"]
        if src == "real":
            row |= {
                "rho_tke": half[src]["std_ratio_uvw"]["mean"] ** 2,
                "ssr": half[src]["ssr_uvw"]["mean"],
                "ri_speed": sc["rank_ri_speed"],
                "crps_ratio": 1.0,
            }
        else:
            row |= {
                "rho_tke": sc["tke_ratio"],
                "ssr": sc["ssr_uvw"],
                "ri_speed": sc["rank_ri_speed"],
                "crps_ratio": sc["crps_ratio_uvw"],
            }
        if "state" in r:
            st = r["state"]["split_half"][src]
            row |= {k: st[k]["mean"] for k in STATE_KEYS}
        out[name] = row
    return out


def summarize(root: pathlib.Path) -> dict[str, Any]:
    """summary.json: per source, [mean, population std] across the geometries
    (all, unseen, seen) of the per_geometry_summary quantities."""
    res = [json.loads(p.read_text()) for p in sorted(root.glob("sample_*.json"))]
    for r in res:
        state = root / f"state_{r['sample']:04d}.json"
        if state.exists():
            r["state"] = json.loads(state.read_text())
    groups = {
        "all": res,
        "unseen": [r for r in res if not r["seen_in_training"]],
        "seen": [r for r in res if r["seen_in_training"]],
    }
    rows = {r["sample"]: per_geometry_summary(r) for r in res}
    summary: dict[str, Any] = {"n": {g: len(v) for g, v in groups.items()}}
    for g, members in groups.items():
        summary[g] = (
            {
                name: {
                    k: [float(np.mean(v)), float(np.std(v))]
                    for k in rows[members[0]["sample"]][name]
                    for v in [[rows[r["sample"]][name].get(k, np.nan) for r in members]]
                }
                for name in SUMMARY_SOURCES
            }
            if members
            else {}
        )
    summary["per_geometry"] = {
        f"sample_{r['sample']:04d}": {
            "geometry": r["geometry"],
            "seen_in_training": r["seen_in_training"],
            **rows[r["sample"]],
        }
        for r in res
    }
    summary["definitions"] = " ".join(per_geometry_summary.__doc__.split())
    return summary


def _conditioning(
    cfg: DictConfig,
    path: pathlib.Path,
    sample: int,
    traj: int,
    hist: Any,
    params: list[str],
    noise: Any,
    fluid: np.ndarray,
    generate: Any,
    spacing: tuple[float, float, float],
) -> None:
    """Speed and angle sweeps at constant history on one geometry: bulk
    values per draw and the level-mean speed profile (mean over draws)."""
    cc = cfg.generator_ensemble.conditioning
    ec = cfg.generator_ensemble
    draws = int(cc.draws)
    nz = fluid.shape[0]
    z_m = (np.arange(nz) + 0.5) * spacing[0]
    above = [k for k in range(nz) if ec.above_band_m[0] <= z_m[k] <= ec.above_band_m[1]]
    i_angle, i_speed = params.index("inflow_angle"), params.index("velocity_magnitude")
    rows = []
    for sweep, which, grid in (
        ("speed", i_speed, list(cc.speeds)),
        ("angle", i_angle, list(cc.angles)),
    ):
        for value in grid:
            h = _histories(hist, [value] * draws, which)
            fields = generate(traj, h, noise[:draws])
            sp = speed(fields)
            mo = ensemble_moments(sp, fluid)
            rows.append(
                {
                    "sweep": sweep,
                    "speed_in": float(h[0, -1, i_speed]),
                    "angle_in": float(h[0, -1, i_angle]),
                    "ped": bulk_values(fields, fluid, [0]),
                    "above": bulk_values(fields, fluid, above),
                    "profile": level_mean(mo["mean"], mo["z"], nz)[0],
                }
            )
    ds = xr.Dataset(
        {
            "sweep": (("condition",), [r["sweep"] for r in rows]),
            "speed_in": (("condition",), [r["speed_in"] for r in rows]),
            "angle_in": (("condition",), [r["angle_in"] for r in rows]),
            "bulk_speed": (
                ("condition", "band_bulk", "draw"),
                [[r[b]["speed"] for b in ("ped", "above")] for r in rows],
            ),
            "bulk_direction": (
                ("condition", "band_bulk", "draw"),
                [[r[b]["direction"] for b in ("ped", "above")] for r in rows],
            ),
            "profile_speed": (("condition", "z"), [r["profile"] for r in rows]),
        },
        coords={
            "band_bulk": ["pedestrian", "above"],
            "z": z_m,
            "draw": np.arange(draws),
        },
        attrs={
            "sample": sample,
            "speed_ref": float(hist[-1, i_speed]),
            "angle_ref": float(hist[-1, i_angle]),
        },
    )
    ds.to_netcdf(path)


@hydra.main(  # type: ignore[misc, unused-ignore]
    version_base=None, config_path="configs", config_name="scales"
)
def main(cfg: DictConfig) -> None:
    run(cfg)


if __name__ == "__main__":
    main()
