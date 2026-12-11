"""Autoencoder ablations for the SCALES paper: spatial modes, the autoencoder
as the time-stepper deploys it, cost, equal-compression baselines, latent
statistics.

Config: configs/scales.yaml, block `autoencoder_ablation` (+ `seed`, `split`,
`device`, `results_dir`). Each stage caches one small file per variant and
trajectory under `{results_dir}/ae_ablation/cache/`, so a rerun resumes. GPU
work holds the campaign's GPU flock (`gpu_lock`) per trajectory only:

    pixi run -e cuda python papers/SCALES_experiments/compute_ae_ablation.py \
        'autoencoder_ablation.stages=[modes,deployed,latent,pod]'
    pixi run -e dev python papers/SCALES_experiments/compute_ae_ablation.py \
        'autoencoder_ablation.stages=[baselines,summarize]' device=cpu
    # timing: run the whole stage under the lock (exclusive GPU)
    flock .temp/scales_campaign/gpu.lock pixi run -e cuda python \
        papers/SCALES_experiments/compute_ae_ablation.py 'autoencoder_ablation.stages=[timing]'

Stages (`autoencoder_ablation.stages`):

  modes      S and B (trained in local mode) reconstruct the evaluated
             snapshots of both test splits in every spatial mode of `modes`
             with their frozen weights (posterior-mean latent); `local_blend`
             is local followed by the library's shifted-tiling blend
             (`TadpoleAE.blend_shifted_tilings`) of the decoded field.
  deployed   the autoencoder inside the time-stepper checkpoints of
             `deployed`: their LoRA-adapted (merged) encoder and decoder, in
             the stepper's spatial mode (global), y-periodic as in the
             rollouts, the latent unchanged (`_ae_reference_recon`: stepper
             subnetwork bypassed, encoder-decoder skips zeroed).
  latent     local-mode posterior statistics (mean / std per channel, KL,
             histograms, per-token samples with height and building fraction)
             and decoder robustness: latent + eps * (per-channel latent std) *
             N(0, 1) noise, and latents sampled from the posterior.
  baselines  equal-compression baselines on the same snapshots (CPU): 2^3 (or
             16x) average-pool coarsening + trilinear / tricubic upsampling,
             and DCT low-pass truncation per 16x32x32 tile or per domain.
  pod        per-tile POD with as many coefficients per tile as the latents
             of B and S have values (2048, 1024), fitted leave-one-trajectory-
             out on test snapshots outside the evaluated subset (the training
             split is not on this machine); Gram matrices in
             `baselines.pod.bulk_dir`.
  timing     encode / decode wall time (CUDA-synchronised, warm-up excluded,
             median of `repeats`) and peak memory per mode and domain size.
  summarize  combines the caches into the files below.

Per trajectory, with compute_ae.py's definitions (fluid cells, m/s; reported
as mean and population std across trajectories): RMSE over u, v, w; nRMSE =
sqrt(mean_n MSE_n / U_in,n^2) (U_in the snapshot's inflow speed); rel. L2 per
snapshot, then mean; R2 pooled; PSNR = 20 log10(R / RMSE_uvw) with R the
split-wide range of the true |U| (compute_ae's pooled value); rho_E and
LSD_y from compute_ae.line_spectra on spanwise (y) lines above the canopy,
u + v + w summed: rho_E = energy ratio at wavelengths below 32 m, LSD_y = RMS
over k of 10 log10(E_rec / E_true). New here:

  jump ratio     J_a: RMS over fluid neighbour pairs along axis a straddling
                 an inner face of the 16 x 32 x 32 tiles of (recon jump - true
                 jump), over the same RMS for the pairs straddling the centre
                 planes of the 16-cell latent cells (1: no seam);
                 `latent_jump_ratio`: the same across the latent-cell
                 boundaries inside a tile (y, x: in-tile position 16)
  tile position  squared error per position inside the tile, for full tiles
                 and for zero-padded partial tiles separately
  edge tiles     RMSE in the first and last tile column along x and y and in
                 the core tiles (neither), with trajectories split by whether
                 the last column is a zero-padded partial tile (n mod 32 != 0)

Outputs, in `{results_dir}/ae_ablation/`:
  summary.json       metrics per dataset and variant (modes, deployed,
                     baselines, perturbations), parameter counts, latent
                     shapes and compression ratios, settings
  main_baseline.json the main-table baseline row (best 8x baseline per split)
  tile_position.nc   squared error per in-tile position, full / partial tiles
  latent.nc          latent statistics per model and dataset
  seam_slices.nc     reconstruction error at one height of one snapshot per
                     dataset and mode
  timing.json        timing and memory per model, mode and domain size
"""

from __future__ import annotations

import json
import pathlib
import sys
import time
from typing import Any, Callable

import hydra
import numpy as np
import xarray as xr
from omegaconf import DictConfig, OmegaConf

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "utils"))

VARIABLES = ("u", "v", "w", "speed")
TILE = (16, 32, 32)
SEAM_LEVEL_M = 10.0  # height of the stored error slices

# ---------------------------------------------------------------------------
# Metrics (pure numpy; definitions copied from compute_ae.py so the numbers are
# comparable, tested in tests/test_ae_ablation.py)
# ---------------------------------------------------------------------------


def with_speed(fields: np.ndarray) -> np.ndarray:
    """Append |U| to (..., 3, z, y, x) velocity fields -> (..., 4, z, y, x)."""
    speed = np.sqrt((fields**2).sum(axis=-4, keepdims=True))
    return np.concatenate([fields, speed], axis=-4)


def snapshot_sums(truth: np.ndarray, recon: np.ndarray, fluid: np.ndarray) -> dict:
    """Per-variable sums (sse, sum and sum2 of the truth, count) over fluid cells."""
    t = truth[:, fluid].astype(np.float64)
    e = recon[:, fluid].astype(np.float64) - t
    return {
        "sse": (e**2).sum(axis=1),
        "sum": t.sum(axis=1),
        "sum2": (t**2).sum(axis=1),
        "count": np.full(len(t), float(t.shape[1])),
    }


def metrics_from_sums(s: dict) -> dict:
    count = np.maximum(s["count"], 1.0)
    sst = s["sum2"] - s["sum"] ** 2 / count
    return {
        "rmse": np.sqrt(s["sse"] / count),
        "rel_l2": np.sqrt(s["sse"] / np.maximum(s["sum2"], 1e-30)),
        "r2": 1.0 - s["sse"] / np.maximum(sst, 1e-30),
    }


def psnr(rmse: float, data_range: float) -> float:
    return float(20.0 * np.log10(data_range / max(rmse, 1e-12)))


def summarize(sums: dict, rel_l2: np.ndarray, speed_range: float) -> dict:
    """compute_ae.summarize: per-variable RMSE, R2 (pooled), rel. L2 (mean over
    snapshots), RMSE over u, v, w and PSNR against the |U| range."""
    m = metrics_from_sums(sums)
    rmse_vel = float(np.sqrt(sums["sse"][:3].sum() / sums["count"][:3].sum()))
    rel = np.asarray(rel_l2).reshape(-1, len(VARIABLES))
    return {
        "per_variable": {
            v: {
                "rmse": float(m["rmse"][i]),
                "rel_l2": float(rel[:, i].mean()),
                "r2": float(m["r2"][i]),
            }
            for i, v in enumerate(VARIABLES)
        },
        "rmse_velocity": rmse_vel,
        "speed_range": float(speed_range),
        "psnr_db": psnr(rmse_vel, speed_range),
        "num_snapshots": int(rel.shape[0]),
    }


def inner_face_distance(n: int, t: int) -> np.ndarray:
    """(n,) cells between each index and the nearest inner tile face of an axis
    of n cells tiled by t from 0 (0: touching a face; inf: no inner face)."""
    faces = np.arange(t, n, t)  # a face lies between cells f - 1 and f
    if faces.size == 0:
        return np.full(n, np.inf)
    i = np.arange(n)[:, None]
    return np.minimum(np.abs(i - faces), np.abs(i - (faces - 1))).min(axis=1)


LATENT_STRIDE = 16  # cells per latent cell along every axis


def jump_sums(
    truth: np.ndarray, recon: np.ndarray, fluid: np.ndarray, tile: tuple[int, ...]
) -> dict:
    """Per axis (z, y, x) and component: summed squared (recon jump - true
    jump) over fluid neighbour pairs across an inner tile face (`face_*`),
    across a latent-cell boundary inside a tile (`latent_*`, x and y only:
    a tile is one latent cell high) and across the centre plane of a latent
    cell (`centre_*`, the control). `truth`, `recon`: (C, z, y, x)."""
    keys = ("face", "latent", "centre")
    out = {f"{k}_sse": np.zeros((3, truth.shape[0])) for k in keys}
    out |= {f"{k}_count": np.zeros(3) for k in keys}
    for a in range(3):
        n = truth.shape[1 + a]
        err = np.diff(recon.astype(np.float64), axis=1 + a) - np.diff(
            truth.astype(np.float64), axis=1 + a
        )
        lo = [slice(None)] * 3
        hi = [slice(None)] * 3
        lo[a], hi[a] = slice(0, n - 1), slice(1, n)
        pair = fluid[tuple(lo)] & fluid[tuple(hi)]
        shape = [1, 1, 1]
        shape[a] = n - 1
        pos = np.arange(1, n)  # pair between cells pos - 1 and pos
        planes = {
            "face": pos % tile[a] == 0,
            "latent": (pos % LATENT_STRIDE == 0) & (pos % tile[a] != 0),
            "centre": pos % LATENT_STRIDE == LATENT_STRIDE // 2,
        }
        for key, plane in planes.items():
            sel = pair & plane.reshape(shape)
            out[f"{key}_sse"][a] = (err**2)[:, sel].sum(axis=1)
            out[f"{key}_count"][a] = float(sel.sum())
    return out


def tile_position_sums(
    truth: np.ndarray, recon: np.ndarray, fluid: np.ndarray, tile: tuple[int, ...]
) -> dict:
    """Squared error (C, *tile) and fluid-cell count (*tile,) summed by position
    inside the tile (grid tiled from index 0), separately for the `full` tiles
    and the partial ones along y and along x (`partial_y`, `partial_x`: the
    last tile along that axis when it is not a multiple of the tile, zero-padded
    by the autoencoder)."""
    pads = [(0, (-n) % t) for n, t in zip(fluid.shape, tile)]
    f = np.pad(fluid, pads)
    e2 = np.pad((recon.astype(np.float64) - truth) ** 2, [(0, 0)] + pads) * f
    c = e2.shape[0]
    u, v, w = (n // t for n, t in zip(f.shape, tile))
    shape = (u, tile[0], v, tile[1], w, tile[2])
    e2 = e2.reshape(c, *shape)
    f = f.reshape(shape)
    part_v = np.zeros(v, dtype=bool)
    part_w = np.zeros(w, dtype=bool)
    part_v[-1] = fluid.shape[1] % tile[1] != 0
    part_w[-1] = fluid.shape[2] % tile[2] != 0
    py = np.broadcast_to(part_v[:, None], (v, w))  # (V, W): partial along y
    px = np.broadcast_to(part_w[None, :], (v, w))
    out = {}
    for key, sel in (("full", ~(py | px)), ("partial_y", py), ("partial_x", px)):
        m = sel[None, None, :, None, :, None]
        out[f"pos_sse_{key}"] = (e2 * m).sum(axis=(1, 3, 5))
        out[f"pos_count_{key}"] = (f * m).sum(axis=(0, 2, 4)).astype(np.float64)
    return out


def above_canopy_levels(fluid: np.ndarray) -> np.ndarray:
    """Levels from the first entirely fluid level up (compute_ae's `above`
    band)."""
    open_levels = np.flatnonzero(fluid.all(axis=(1, 2)))
    k_c = int(open_levels[0]) if open_levels.size else fluid.shape[0]
    return np.arange(k_c, fluid.shape[0])


def edge_classes(shape: tuple[int, int, int], tile: tuple[int, ...]) -> dict:
    """Horizontal tile classes of a (z, y, x) grid tiled from index 0: the
    first and last tile column along y and x (the last one zero-padded when
    the axis is not a multiple of the tile) and the `core` tiles that are
    neither; boolean (z, y, x) masks."""
    nz, ny, nx = shape
    iy, ix = np.arange(ny) // tile[1], np.arange(nx) // tile[2]
    y, x = iy[:, None], ix[None, :]
    plane = {
        "y_first": (y == 0) & (x >= 0),
        "y_last": (y == iy.max()) & (x >= 0),
        "x_first": (x == 0) & (y >= 0),
        "x_last": (x == ix.max()) & (y >= 0),
        "core": (y > 0) & (y < iy.max()) & (x > 0) & (x < ix.max()),
    }
    return {k: np.broadcast_to(v, shape) for k, v in plane.items()}


EDGE_CLASSES = ("y_first", "y_last", "x_first", "x_last", "core")


def edge_metrics(parts: list[dict]) -> dict:
    """RMSE (u, v, w pooled; and |U|) per edge class over the far-end tile
    column, split into trajectories whose far tile is zero-padded or full, and
    the ratio to the core tiles of the same trajectories."""
    out: dict[str, Any] = {}
    for axis in "yx":
        for kind in ("padded", "full"):
            sel = [
                p for p in parts if (float(p[f"pad_{axis}"]) > 0) == (kind == "padded")
            ]
            if not sel:
                continue
            tot = combine(sel)
            entry: dict[str, Any] = {"trajectories": len(sel)}
            for cls in (f"{axis}_first", f"{axis}_last", "core"):
                sse, n = tot[f"edge_{cls}_sse"], float(tot[f"edge_{cls}_count"])
                entry[cls] = {
                    "rmse_velocity": float(np.sqrt(sse[:3].sum() / max(3 * n, 1))),
                    "rmse_speed": float(np.sqrt(sse[3] / max(n, 1))),
                }
            core = entry["core"]["rmse_velocity"]
            for cls in (f"{axis}_first", f"{axis}_last"):
                entry[cls]["ratio_to_core"] = entry[cls]["rmse_velocity"] / core
            out[f"{axis}_{kind}"] = entry
    return out


class Accumulator:
    """Sums of one variant on one trajectory (all metrics of the summary).

    Per-snapshot sums (`snap_*`) and the snapshot `times` are kept for the
    per-trajectory nRMSE; spanwise (y) line spectra above the canopy feed
    rho_E and LSD_y exactly as in compute_ae.py."""

    def __init__(self, dy: float) -> None:
        self.dy = dy
        self.d: dict[str, Any] = {}
        self.rel: list[np.ndarray] = []
        self.snap: dict[str, list] = {"snap_sse": [], "snap_count": [], "snap_sum2": []}
        self.times: list[int] = []

    def _add(self, key: str, value: Any) -> None:
        value = np.asarray(value, dtype=np.float64)
        self.d[key] = value if key not in self.d else self.d[key] + value

    def add(
        self, truth3: np.ndarray, recon3: np.ndarray, fluid: np.ndarray, time: int = -1
    ) -> None:
        import compute_ae as cae

        truth, recon = with_speed(truth3), with_speed(recon3)
        s = snapshot_sums(truth, recon, fluid)
        for key, value in s.items():
            self._add(key, value)
        self.rel.append(metrics_from_sums(s)["rel_l2"])
        self.snap["snap_sse"].append(s["sse"])
        self.snap["snap_count"].append(s["count"])
        self.snap["snap_sum2"].append(s["sum2"])
        self.times.append(int(time))
        speed = truth[3][fluid]
        lo, hi = float(speed.min()), float(speed.max())
        self.d["speed_min"] = min(self.d.get("speed_min", np.inf), lo)
        self.d["speed_max"] = max(self.d.get("speed_max", -np.inf), hi)
        for key, value in jump_sums(truth3, recon3, fluid, TILE).items():
            self._add(f"jump_{key}", value)
        e4 = (recon.astype(np.float64) - truth) ** 2
        for cls, mask in edge_classes(fluid.shape, TILE).items():
            sel = mask & fluid
            self._add(f"edge_{cls}_sse", e4[:, sel].sum(axis=1))
            self._add(f"edge_{cls}_count", float(sel.sum()))
        self.d["pad_y"] = np.float64(fluid.shape[1] % TILE[1])
        self.d["pad_x"] = np.float64(fluid.shape[2] % TILE[2])
        for key, value in tile_position_sums(truth3, recon3, fluid, TILE).items():
            self._add(key, value)
        levels = above_canopy_levels(fluid)
        k, et, n = cae.line_spectra(truth3, fluid, levels, "y", self.dy)
        _, er, _ = cae.line_spectra(recon3, fluid, levels, "y", self.dy)
        self.d["k_y"] = k
        self._add("spec_y_true", et)
        self._add("spec_y_recon", er)
        self._add("spec_y_lines", float(n))

    def save(self, path: pathlib.Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp.npz")
        snaps = {k: np.stack(v) for k, v in self.snap.items()}
        np.savez(
            tmp,
            rel_l2=np.stack(self.rel),
            times=np.asarray(self.times),
            **snaps,
            **self.d,
        )
        tmp.rename(path)


def load_cache(path: pathlib.Path) -> dict:
    with np.load(path) as f:
        return {k: f[k] for k in f.files}


def combine(parts: list[dict]) -> dict:
    """Sum trajectory caches (min/max for the speed range, stacked rel. L2)."""
    out: dict[str, Any] = {}
    for p in parts:
        for k, v in p.items():
            if k not in out:
                out[k] = v.copy()
            elif k == "speed_min":
                out[k] = np.minimum(out[k], v)
            elif k == "speed_max":
                out[k] = np.maximum(out[k], v)
            elif k in ("rel_l2", "times") or k.startswith("snap_"):
                out[k] = np.concatenate([out[k], v])
            elif k in ("k_y", "pad_y", "pad_x") or k.startswith("spec_y"):
                continue  # per trajectory only (grids differ)
            else:
                out[k] = out[k] + v
    return out


def jump_metrics(s: dict) -> dict:
    """Jump ratios J_a (pooled over u, v, w) across inner tile faces and across
    the latent-cell boundaries inside a tile, from summed caches."""
    rmse = lambda sse, n: float(np.sqrt(sse.sum() / max(3 * n, 1)))  # noqa: E731
    jumps: dict[str, dict] = {"face": {}, "latent": {}}
    for a, axis in enumerate("zyx"):
        ref = rmse(s["jump_centre_sse"][a], float(s["jump_centre_count"][a]))
        for key in jumps:
            n = float(s[f"jump_{key}_count"][a])
            val = rmse(s[f"jump_{key}_sse"][a], n)
            jumps[key][axis] = val / ref if ref > 0 and n > 0 else float("nan")
    return {"jump_ratio": jumps["face"], "latent_jump_ratio": jumps["latent"]}


RHO_E_WAVELENGTH_M = 32.0  # compute_ae / plot_ae rho_E: wavelengths below 8 cells


def trajectory_metrics(p: dict, inflow: np.ndarray | None, speed_range: float) -> dict:
    """Per-trajectory scalars with compute_ae.py's definitions: RMSE (m/s),
    nRMSE = sqrt(mean_n MSE_n / U_in,n^2), rel. L2 per snapshot then mean, R2
    pooled over the trajectory, PSNR = 20 log10(split range of true |U| /
    RMSE_uvw), rho_E and LSD_y from the spanwise spectra above the canopy
    (u + v + w summed), and the jump ratios."""
    import compute_ae as cae

    m = metrics_from_sums({k: p[k] for k in ("sse", "sum", "sum2", "count")})
    out: dict[str, float] = {}
    sse3, cnt3 = p["snap_sse"][:, :3].sum(axis=1), p["snap_count"][:, :3].sum(axis=1)
    out["rmse_uvw"] = float(np.sqrt(sse3.sum() / cnt3.sum()))
    out["psnr"] = psnr(out["rmse_uvw"], speed_range)
    if inflow is not None:
        out["nrmse_uvw"] = float(np.sqrt((sse3 / cnt3 / inflow**2).mean()))
    rel = np.asarray(p["rel_l2"]).mean(axis=0)
    for i, v in enumerate(VARIABLES):
        out[f"rmse_{v}"] = float(m["rmse"][i])
        out[f"r2_{v}"] = float(m["r2"][i])
        out[f"rel_l2_{v}"] = float(rel[i])
    if float(p.get("spec_y_lines", 0)) > 0:
        n = float(p["spec_y_lines"])
        et = p["spec_y_true"].sum(axis=0, keepdims=True) / n
        er = p["spec_y_recon"].sum(axis=0, keepdims=True) / n
        out["rho_E"] = float(
            cae.band_energy_ratio(p["k_y"], er, et, 2 * np.pi / RHO_E_WAVELENGTH_M)[0]
        )
        out["lsd_y"] = float(cae.log_spectral_distance_logk(p["k_y"], er, et)[0])
    j = jump_metrics(p)
    for kind in ("jump_ratio", "latent_jump_ratio"):
        for axis, val in j[kind].items():
            if np.isfinite(val):
                out[f"{kind}_{axis}"] = float(val)
    return out


def across(values: list[dict[str, float]]) -> dict[str, dict[str, float]]:
    """mean, population std, min, max across trajectories (compute_ae.across)."""
    keys = [k for k in values[0] if all(k in v for v in values)]
    return {
        k: {
            "mean": float(np.mean([v[k] for v in values])),
            "std": float(np.std([v[k] for v in values])),
            "min": float(np.min([v[k] for v in values])),
            "max": float(np.max([v[k] for v in values])),
        }
        for k in keys
    }


def variant_summary(
    parts: list[dict], inflows: list[np.ndarray | None], speed_range: float
) -> dict:
    """Per-trajectory metrics and their spread across trajectories (`traj`),
    the pooled jump ratios and the edge-tile analysis of one variant."""
    per_traj = [trajectory_metrics(p, u, speed_range) for p, u in zip(parts, inflows)]
    total = combine(parts)
    return {
        "traj": across(per_traj),
        "per_trajectory": per_traj,
        "pooled": jump_metrics(total),
        "edges": edge_metrics(parts),
        "num_snapshots": int(len(total["rel_l2"])),
    }


# ---------------------------------------------------------------------------
# Baselines (pure numpy / torch on the CPU; working space: z-scored state,
# building cells zero, like the autoencoder input)
# ---------------------------------------------------------------------------


def pool_upsample(
    x: np.ndarray, fluid: np.ndarray, factors: tuple[int, ...], kind: str
) -> np.ndarray:
    """Average-pool (C, z, y, x) by `factors` and upsample back.

    kind `fluid_linear`: fluid-weighted average and normalised trilinear
    interpolation (sum over fluid only, the mask is known to both sides);
    `linear` / `cubic`: plain average of the zero-filled field, trilinear /
    tricubic upsampling. The result is zero in building cells."""
    import torch
    import torch.nn.functional as F

    f = tuple(int(v) for v in factors)
    xt = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))[None]
    m = torch.from_numpy(fluid.astype(np.float32))[None, None]
    if kind == "fluid_linear":
        w = F.avg_pool3d(m, f)
        xc = F.avg_pool3d(xt * m, f) / w.clamp_min(1e-6)
        up = lambda t: F.interpolate(  # noqa: E731
            t, size=x.shape[1:], mode="trilinear", align_corners=False
        )
        rec = up(xc * w) / up(w).clamp_min(1e-6)
        return (rec[0] * m[0]).numpy()
    xc = F.avg_pool3d(xt, f)
    if kind == "linear":
        rec = F.interpolate(xc, size=x.shape[1:], mode="trilinear", align_corners=False)
        return (rec[0] * m[0]).numpy()
    if kind == "cubic":
        from scipy.ndimage import zoom

        rec = np.stack(
            [zoom(c, f, order=3, grid_mode=True, mode="nearest") for c in xc[0].numpy()]
        )
        return rec * fluid
    raise ValueError(kind)


def dct_lowpass(
    x: np.ndarray, fluid: np.ndarray, factors: tuple[int, ...], per_tile: bool
) -> np.ndarray:
    """Keep the lowest 1/f_a orthonormal DCT-II modes per axis of (C, z, y, x),
    per 16x32x32 tile (zero-padded to whole tiles) or of the whole domain."""
    from scipy.fft import dctn, idctn

    if per_tile:
        pads = [(0, 0)] + [(0, (-n) % t) for n, t in zip(x.shape[1:], TILE)]
        xp = np.pad(x.astype(np.float64), pads)
        c = xp.shape[0]
        u, v, w = (n // t for n, t in zip(xp.shape[1:], TILE))
        tiles = xp.reshape(c, u, TILE[0], v, TILE[1], w, TILE[2])
        coef = dctn(tiles, axes=(2, 4, 6), norm="ortho")
        keep = [t // f for t, f in zip(TILE, factors)]
        mask = np.zeros(TILE, dtype=bool)
        mask[: keep[0], : keep[1], : keep[2]] = True
        coef *= mask[None, None, :, None, :, None, :]
        rec = idctn(coef, axes=(2, 4, 6), norm="ortho").reshape(xp.shape)
        rec = rec[:, : x.shape[1], : x.shape[2], : x.shape[3]]
    else:
        coef = dctn(x.astype(np.float64), axes=(1, 2, 3), norm="ortho")
        keep = [n // f for n, f in zip(x.shape[1:], factors)]
        out = np.zeros_like(coef)
        out[:, : keep[0], : keep[1], : keep[2]] = coef[
            :, : keep[0], : keep[1], : keep[2]
        ]
        rec = idctn(out, axes=(1, 2, 3), norm="ortho")
    return (rec * fluid).astype(np.float32)


def baseline_variants(ratios: dict) -> dict[str, tuple]:
    """name -> (method, factors) for every configured compression ratio."""
    out: dict[str, tuple] = {}
    for ratio, factor_list in ratios.items():
        for i, f in enumerate(factor_list):
            f = tuple(int(v) for v in f)
            assert int(np.prod(f)) == int(ratio), (ratio, f)
            tag = f"r{int(ratio)}_{''.join(map(str, f))}"
            out[f"pool_fluid_linear_{tag}"] = ("fluid_linear", f)
            out[f"pool_linear_{tag}"] = ("linear", f)
            if i == 0:
                out[f"pool_cubic_{tag}"] = ("cubic", f)
            out[f"dct_tile_{tag}"] = ("dct_tile", f)
            out[f"dct_domain_{tag}"] = ("dct_domain", f)
    return out


def apply_baseline(
    method: str, factors: tuple, x: np.ndarray, fluid: np.ndarray
) -> np.ndarray:
    if method in ("fluid_linear", "linear", "cubic"):
        return pool_upsample(x, fluid, factors, method)
    return dct_lowpass(x, fluid, factors, per_tile=method == "dct_tile")


def to_working(state: np.ndarray, fluid: np.ndarray, mean: np.ndarray, std: np.ndarray):  # type: ignore[no-untyped-def]
    """Physical (3, z, y, x) -> z-scored with building cells zero (AE input)."""
    return ((state - mean[:, None, None, None]) / std[:, None, None, None]) * fluid


def from_working(x: np.ndarray, fluid: np.ndarray, mean: np.ndarray, std: np.ndarray):  # type: ignore[no-untyped-def]
    return (x * std[:, None, None, None] + mean[:, None, None, None]) * fluid


# ---------------------------------------------------------------------------
# POD (per tile, shared over u, v, w like the single-channel autoencoder)
# ---------------------------------------------------------------------------


def tiles_of(x: np.ndarray) -> np.ndarray:
    """(C, z, y, x) zero-padded to whole tiles -> (C*U*V*W, 16*32*32) rows."""
    pads = [(0, 0)] + [(0, (-n) % t) for n, t in zip(x.shape[1:], TILE)]
    xp = np.pad(x, pads)
    c = xp.shape[0]
    u, v, w = (n // t for n, t in zip(xp.shape[1:], TILE))
    t = xp.reshape(c, u, TILE[0], v, TILE[1], w, TILE[2]).transpose(0, 1, 3, 5, 2, 4, 6)
    return t.reshape(-1, int(np.prod(TILE)))


def untile(rows: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """Inverse of `tiles_of` for a (C, z, y, x) `shape`."""
    c = shape[0]
    padded = [n + (-n) % t for n, t in zip(shape[1:], TILE)]
    u, v, w = (n // t for n, t in zip(padded, TILE))
    t = rows.reshape(c, u, v, w, *TILE).transpose(0, 1, 4, 2, 5, 3, 6)
    return t.reshape(c, *padded)[:, : shape[1], : shape[2], : shape[3]]


# ---------------------------------------------------------------------------
# Model evaluation (GPU)
# ---------------------------------------------------------------------------


def snapshot_times(t_len: int, n: int) -> list[int]:
    """The evenly spaced snapshot subset of compute_ae.py."""
    return sorted({int(round(t)) for t in np.linspace(0, t_len - 1, int(n))})


def set_mode(model: Any, mode: str, halo: int) -> None:
    model.spatial_mode, model.halo_size = mode, int(halo)
    model._branch_cache = None


def encode(model: Any, state: Any, geom: Any, feat: Any, std: bool = False) -> tuple:
    """Posterior mean (and std) latent in the model's spatial mode, with the
    context `decode` needs. Local: folded (C*U*V*W, Cl, 1, 2, 2) tiles, chunked
    by `max_internal_batchsize` (local_blend encodes like local); halo/global:
    the (C, Cl, Z, Y, X) latent grid of the library's spatial runner
    (equal-shape tiles batched per call)."""
    import torch
    from einops import rearrange
    from neural_surrogates.architectures._tadpole_spatial import (
        encode_spatial,
        tiling_mode,
    )

    x = model._assemble_working_input(state, geom, feat)
    x_pad, orig = model._pad_to_crop_multiple(x)
    gf = model._branch_features(geom, feat, state)
    gf = model._fold_geom_feats(gf, x_pad.shape[1])
    ctx = {"gf": gf, "pad_shape": tuple(x_pad.shape), "orig": orig, "feat": feat}
    mib = model.ae.max_internal_batchsize
    if tiling_mode(model.spatial_mode) != "local":
        assert not std
        lat, _, _ = encode_spatial(
            model.ae,
            x_pad,
            model.spatial_mode,
            model.encoder_crop_size,
            model.halo_size,
            gf,
            latent_type="mode",
            batch_tiles=True,
        )
        return lat, None, ctx
    b, c, u, v, w = model._fold_dims(x_pad)
    ctx["fold"] = (b, c, u, v, w)
    folded = rearrange(
        x_pad, "B C (U Xc) (V Yc) (W Zc) -> (B C U V W) 1 Xc Yc Zc", U=u, V=v, W=w
    )
    n = folded.shape[0]
    step = mib or n
    means, stds = [], []
    for s in range(0, n, step):
        dist = model.ae.encoder(
            folded[s : s + step], "distribution", _chunk(gf, s, step)
        )
        means.append(dist.mean)
        if std:
            stds.append(dist.std)
    return torch.cat(means), (torch.cat(stds) if std else None), ctx


def _chunk(gf: Any, s: int, step: int) -> Any:
    return None if gf is None else [f[s : s + step] for f in gf]


def decode(model: Any, latent: Any, ctx: dict, geom: Any) -> Any:
    """Physical-units reconstruction (B, C, z, y, x), buildings zero;
    local_blend: the local one after the library's shifted-tiling blend."""
    import torch
    from einops import rearrange
    from neural_surrogates.architectures._tadpole_spatial import (
        decode_spatial,
        tiling_mode,
    )

    gf = ctx["gf"]
    if tiling_mode(model.spatial_mode) == "local":
        b, c, u, v, w = ctx["fold"]
        n = latent.shape[0]
        step = model.ae.max_internal_batchsize or n
        out = torch.cat(
            [
                model.ae.decoder(latent[s : s + step].contiguous(), _chunk(gf, s, step))
                for s in range(0, n, step)
            ]
        )
        recon = rearrange(
            out,
            "(B C U V W) 1 Xc Yc Zc -> B C (U Xc) (V Yc) (W Zc)",
            B=b,
            C=c,
            U=u,
            V=v,
            W=w,
        )
    else:
        recon = decode_spatial(
            model.ae,
            latent,
            model.spatial_mode,
            model.encoder_crop_size,
            model.halo_size,
            gf,
            batch_tiles=True,
        ).reshape(ctx["pad_shape"])
    d, h, w_ = ctx["orig"]
    recon = recon[..., :d, :h, :w_]
    state = model._denormalize_state(recon[:, : model.n_state_channels])
    state = state * model._batched_mask(geom, state)
    if model.spatial_mode == "local_blend":
        state = model.blend_shifted_tilings(state, geom, ctx["feat"])
    return state


def with_oom_fallback(fn: Callable, model: Any, fallbacks: Any) -> Any:
    """Run fn(); after a CUDA out-of-memory error, retry with the
    encoder/decoder chunked to each of `fallbacks` crops per call in turn
    (the setting that worked is kept for the next calls)."""
    import gc

    import torch

    current = model.ae.max_internal_batchsize
    options = [current] + [
        int(f) for f in fallbacks if current is None or int(f) < current
    ]
    for i, mib in enumerate(options):
        model.ae.max_internal_batchsize = mib
        try:
            return fn()
        except torch.OutOfMemoryError:
            if i == len(options) - 1:
                raise
        # Outside the except block, so the failed call's tensors are released.
        gc.collect()
        torch.cuda.empty_cache()
        print(
            f"  out of memory: max_internal_batchsize -> {options[i + 1]}", flush=True
        )
    raise AssertionError("unreachable")


class Setup:
    """Datasets, snapshot subsets and per-dataset constants shared by the stages."""

    def __init__(self, cfg: DictConfig) -> None:
        from eval_common import grid_spacing, open_dataset

        self.cfg = cfg
        self.ev = cfg.autoencoder_ablation
        self.out = pathlib.Path(cfg.results_dir) / "ae_ablation"
        self.cache = self.out / "cache"
        first = next(iter(self.ev.models.values()))
        self.train_cfg = OmegaConf.load(pathlib.Path(first) / "config.yaml")
        self.data: dict[str, Any] = {}
        self.dy: dict[str, float] = {}
        for name, path in self.ev.datasets.items():
            data = open_dataset(self.train_cfg, path, cfg.split, random_crop_size=None)
            self.data[name] = data
            _, self.dy[name], _ = grid_spacing(data, 0)

    def trajectories(self, name: str) -> range:
        return range(len(self.data[name]._state_files))

    def times(self, name: str, traj: int, n: int | None = None) -> list[int]:
        n = int(self.ev.snapshots_per_trajectory) if n is None else n
        return snapshot_times(self.data[name]._traj_lengths[traj], n)

    def states(self, name: str, traj: int, times: list[int]) -> np.ndarray:
        """(T, 3, z, y, x) states, cached as .npy in `baselines.pod.bulk_dir`:
        the Barcelona files are chunked by 144 time steps, so every read of a
        few snapshots decompresses the whole file."""
        import hashlib

        from eval_common import load_states

        key = hashlib.sha1(str(list(times)).encode()).hexdigest()[:12]
        path = (
            pathlib.Path(self.ev.baselines.pod.bulk_dir)
            / "states"
            / f"{name}_traj{traj:02d}_{key}.npy"
        )
        if path.exists():
            return np.load(path)
        states = load_states(self.data[name], traj, times)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path.with_suffix(".tmp.npy"), states)
        path.with_suffix(".tmp.npy").rename(path)
        return states

    def fluid(self, name: str, traj: int) -> np.ndarray:
        return self.data[name].geometry_for(traj).numpy().astype(bool)

    def accumulator(self, name: str) -> Accumulator:
        return Accumulator(self.dy[name])

    def inflow(self, name: str, traj: int) -> np.ndarray:
        """Inflow speed U_in (param `velocity_magnitude`) of every saved step."""
        state = self.data[name]._state_files[traj]
        param = state.parent.parent.parent / "param" / self.cfg.split / state.name
        with xr.open_dataset(param) as ds:
            return ds["velocity_magnitude"].values.astype(float)

    def speed_range(self, name: str, parts: list[dict]) -> tuple[float, str]:
        """Split-wide range of the true |U|: compute_ae's pooled value of the
        same split when present, else the range over the evaluated snapshots."""
        ae_name = pathlib.Path(str(next(iter(self.ev.models.values())))).name
        path = (
            pathlib.Path(self.cfg.results_dir) / "ae" / ae_name / name / "summary.json"
        )
        if path.exists():
            pooled = json.loads(path.read_text()).get("pooled", {})
            for key in ("speed_range_m_s", "speed_range"):
                if key in pooled:
                    return float(pooled[key]), f"{path} pooled.{key}"
        lo = min(float(p["speed_min"]) for p in parts)
        hi = max(float(p["speed_max"]) for p in parts)
        return hi - lo, "evaluated snapshots"

    def lock(self) -> Any:
        """The campaign's GPU flock (compute_ae.gpu_lock), held per trajectory."""
        import compute_ae as cae

        return cae.gpu_lock(None if self.ev.gpu_lock is None else str(self.ev.gpu_lock))

    def path(self, name: str, variant: str, traj: int) -> pathlib.Path:
        return self.cache / name / variant / f"traj_{traj:02d}.npz"


def load_ae(model_dir: str, dev: Any) -> Any:
    from eval_common import load_model

    model, _ = load_model(model_dir, dev)
    model.ae.latent_type = "mode"
    return model


def gpu_inputs(setup: Setup, name: str, traj: int, dev: Any) -> tuple:
    from eval_common import expand

    data = setup.data[name]
    return expand(data.geometry_for(traj), 1, dev), expand(
        data.geom_features_for(traj), 1, dev
    )


def stage_modes(setup: Setup, dev: Any) -> None:
    import torch

    ev = setup.ev
    for size, model_dir in ev.models.items():
        model = load_ae(model_dir, dev)
        for name in ev.datasets:
            for traj in setup.trajectories(name):
                todo = {
                    v: spec
                    for v, spec in ev.modes.items()
                    if not setup.path(name, f"{size}_{v}", traj).exists()
                }
                if not todo:
                    continue
                times = setup.times(name, traj)
                states = setup.states(name, traj, times)
                fluid = setup.fluid(name, traj)
                geom, feat = gpu_inputs(setup, name, traj, dev)
                level = int(
                    np.argmin(
                        np.abs(4.0 * np.arange(fluid.shape[0]) + 2.0 - SEAM_LEVEL_M)
                    )
                )
                for variant, (mode, halo) in todo.items():
                    set_mode(model, mode, halo)
                    model.ae.max_internal_batchsize = None
                    fallback = ev.fallback_max_internal_batchsize[mode]
                    acc = setup.accumulator(name)
                    t0 = time.time()
                    recs = []
                    with setup.lock():
                        for i, s in enumerate(states):
                            x = torch.from_numpy(s[None]).to(dev)

                            def run() -> np.ndarray:
                                with torch.no_grad():
                                    lat, _, ctx = encode(model, x, geom, feat)
                                    rec = decode(model, lat, ctx, geom)
                                return rec[0].float().cpu().numpy()

                            recs.append(with_oom_fallback(run, model, fallback))
                            if mode in ("local", "local_blend") and i == 0:
                                with torch.no_grad():
                                    ref = model(x, geom, feat)[0].float().cpu().numpy()
                                print(
                                    f"  {mode} path vs model.forward: max |diff| "
                                    f"{np.abs(recs[0] - ref).max():.2e} m/s"
                                )
                            del x
                            torch.cuda.empty_cache()
                    for i, (s, rec) in enumerate(zip(states, recs)):
                        acc.add(s, rec, fluid, times[i])
                        if traj == 0 and i == len(states) // 2:
                            d = setup.path(name, f"{size}_{variant}", traj).parent
                            d.mkdir(parents=True, exist_ok=True)
                            np.save(
                                d / "slice.npy",
                                (rec[:, level] - s[:, level]).astype(np.float32),
                            )
                    acc.d["max_internal_batchsize"] = np.float64(
                        model.ae.max_internal_batchsize or 0
                    )
                    acc.save(setup.path(name, f"{size}_{variant}", traj))
                    m = metrics_from_sums(
                        {k: acc.d[k] for k in ("sse", "sum", "sum2", "count")}
                    )
                    print(
                        f"{size} {variant:7s} {name} traj {traj}: rmse u {m['rmse'][0]:.3f} "
                        f"v {m['rmse'][1]:.3f} w {m['rmse'][2]:.3f} m/s "
                        f"({time.time() - t0:.0f} s)",
                        flush=True,
                    )
        del model
        torch.cuda.empty_cache()


def deployed_recon(model: Any, x: Any, geom: Any, skips: bool) -> Any:
    """Reconstruction through a time-stepper's adapted encoder and decoder with
    the latent passed through unchanged (stepper network bypassed). `skips`
    False: `_ae_reference_recon` (encoder-decoder skip residuals zeroed, pure
    encode-decode); True: the gated skips and skip mixing on, i.e. the
    stepper's own path for an identity latent update."""
    from neural_surrogates.architectures._tadpole_spatial import (
        decode_spatial,
        encode_spatial,
    )

    if not skips:
        return model._ae_reference_recon(x, geom, None)
    xin = model._assemble_working_input(x, geom, None)
    xp, (d, h, w) = model._pad_to_crop_multiple(xin)
    feats = model._geom_branch_kwargs(x, geom, None).get("geom_feats")
    args = (model.spatial_mode, model.encoder_crop_size, model.halo_size, feats)
    lat, res, _ = encode_spatial(model.dft, xp, *args, dft=True)
    out = decode_spatial(
        model.dft, lat, *args, residuals=res, skip_mixing=model.skip_mixing
    ).reshape_as(xp)
    state = model._denormalize_state(out[:, : model.n_state_channels, :d, :h, :w])
    return state * model._batched_mask(geom, x)


def stage_deployed(setup: Setup, dev: Any) -> None:
    """The autoencoder as the time-stepper deploys it: the stepper checkpoint's
    LoRA-adapted (merged) encoder and decoder in the stepper's spatial mode,
    y-periodic as in the rollouts (SDF features self-computed, periodic), the
    latent passed through unchanged; variants `<size>_deployed` (skips zeroed:
    pure encode-decode) and `<size>_deployed_skips` (skips on)."""
    import torch
    from eval_common import load_model

    ev = setup.ev
    for size, model_dir in (ev.deployed or {}).items():
        kinds = {f"{size}_deployed": False, f"{size}_deployed_skips": True}
        model = None
        for name in ev.datasets:
            for traj in setup.trajectories(name):
                if all(setup.path(name, v, traj).exists() for v in kinds):
                    continue
                if model is None:
                    model, _ = load_model(
                        model_dir, dev, periodic_y=bool(ev.deployed_periodic_y)
                    )
                times = setup.times(name, traj)
                states = setup.states(name, traj, times)
                fluid = setup.fluid(name, traj)
                geom, _ = gpu_inputs(setup, name, traj, dev)
                recs: dict[str, list] = {v: [] for v in kinds}
                t0 = time.time()
                with setup.lock():
                    for s in states:
                        x = torch.from_numpy(s[None]).to(dev)
                        for v, skips in kinds.items():
                            with torch.no_grad():
                                rec = deployed_recon(model, x, geom, skips)
                            recs[v].append(rec[0].float().cpu().numpy())
                            del rec
                        del x
                        torch.cuda.empty_cache()
                for v in kinds:
                    acc = setup.accumulator(name)
                    for i, (s, rec) in enumerate(zip(states, recs[v])):
                        acc.add(s, rec, fluid, times[i])
                    acc.save(setup.path(name, v, traj))
                    m = metrics_from_sums(
                        {k: acc.d[k] for k in ("sse", "sum", "sum2", "count")}
                    )
                    print(
                        f"{v} ({model.spatial_mode}) {name} traj {traj}: rmse u "
                        f"{m['rmse'][0]:.3f} v {m['rmse'][1]:.3f} w {m['rmse'][2]:.3f} "
                        f"m/s ({time.time() - t0:.0f} s)",
                        flush=True,
                    )
        del model
        torch.cuda.empty_cache()


def latent_cells(fluid: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per latent cell (16^3 cells) of the tile-padded grid: solid fraction of
    its in-domain cells, in-domain fraction and height index; (U, 2V, 2W)."""
    pads = [(0, (-n) % t) for n, t in zip(fluid.shape, TILE)]
    inside = np.pad(np.ones_like(fluid), pads).astype(np.float64)
    solid = np.pad(~fluid, pads).astype(np.float64)
    lz, ly, lx = (n // 16 for n in inside.shape)
    blk = lambda a: a.reshape(lz, 16, ly, 16, lx, 16).sum(axis=(1, 3, 5))  # noqa: E731
    n_in = blk(inside)
    frac_solid = blk(solid) / np.maximum(n_in, 1)
    height = np.broadcast_to(np.arange(lz)[:, None, None], n_in.shape)
    return frac_solid, n_in / 16**3, height


def tokens(lat: Any, fold: tuple) -> np.ndarray:
    """Folded local latents (C*U*V*W, Cl, 1, 2, 2) -> (C, U, 2V, 2W, Cl)."""
    _, c, u, v, w = fold
    a = lat.float().cpu().numpy().reshape(c, u, v, w, lat.shape[1], 1, 2, 2)
    a = a[..., 0, :, :].transpose(0, 1, 2, 5, 3, 6, 4)  # C U V j W k Cl
    return a.reshape(c, u, 2 * v, 2 * w, lat.shape[1])


def stage_latent(setup: Setup, dev: Any) -> None:
    import torch

    ev, lcfg = setup.ev, setup.ev.latent
    mu_edges = np.linspace(-8, 8, 161)
    sig_edges = np.linspace(-4, 1, 101)
    for size, model_dir in ev.models.items():
        model = load_ae(model_dir, dev)
        set_mode(model, "local", 0)
        for name in ev.datasets:
            # Pass 1: posterior statistics.
            for traj in setup.trajectories(name):
                path = setup.path(name, f"{size}_latent", traj)
                if path.exists():
                    continue
                rng = np.random.default_rng([int(setup.cfg.seed), traj])
                times = setup.times(name, traj)
                states = setup.states(name, traj, times)
                fluid = setup.fluid(name, traj)
                geom, feat = gpu_inputs(setup, name, traj, dev)
                solid, inside, height = latent_cells(fluid)
                st: dict[str, Any] = {}

                def add(key: str, value: Any) -> None:
                    st[key] = value if key not in st else st[key] + value

                samples: dict[str, list] = {
                    k: [] for k in ("mu", "comp", "height", "solid", "inside", "sigma")
                }
                done = []  # (snapshot index, variant, clean recon, perturbed recon)
                lock = setup.lock()
                lock.__enter__()
                for i_s, s in enumerate(states):
                    x = torch.from_numpy(s[None]).to(dev)
                    with torch.no_grad():
                        mu, sig, ctx = encode(model, x, geom, feat, std=True)
                    m, sd = tokens(mu, ctx["fold"]), tokens(sig, ctx["fold"])
                    keep = inside > 0  # latent cells with at least one domain cell
                    mk, sk = m[:, keep], sd[:, keep]  # (C, T, Cl)
                    kl = 0.5 * (
                        mk**2 + sk**2 - 1.0 - 2.0 * np.log(np.maximum(sk, 1e-30))
                    )
                    add("n", np.full(mk.shape[0], float(mk.shape[1])))
                    add("mu_sum", mk.sum(axis=1, dtype=np.float64))
                    add("mu_sum2", (mk.astype(np.float64) ** 2).sum(axis=1))
                    add("var_sum", (sk.astype(np.float64) ** 2).sum(axis=1))
                    add("kl_sum", kl.sum(axis=1, dtype=np.float64))
                    add(
                        "mu_hist",
                        np.stack(
                            [np.histogram(mk[c], mu_edges)[0] for c in range(len(mk))]
                        ).astype(np.float64),
                    )
                    add(
                        "logsig_hist",
                        np.stack(
                            [
                                np.histogram(np.log10(sk[c]), sig_edges)[0]
                                for c in range(len(sk))
                            ]
                        ).astype(np.float64),
                    )
                    n_tok = mk.shape[1]
                    for c in range(mk.shape[0]):
                        pick = rng.choice(
                            n_tok,
                            min(n_tok, int(lcfg.tokens_per_snapshot)),
                            replace=False,
                        )
                        samples["mu"].append(mk[c, pick].astype(np.float16))
                        samples["sigma"].append(
                            sk[c, pick].mean(axis=1).astype(np.float32)
                        )
                        samples["comp"].append(np.full(pick.size, c, dtype=np.int8))
                        samples["height"].append(height[keep][pick].astype(np.int8))
                        samples["solid"].append(solid[keep][pick].astype(np.float32))
                        samples["inside"].append(inside[keep][pick].astype(np.float32))
                    del x, mu, sig
                    torch.cuda.empty_cache()
                path.parent.mkdir(parents=True, exist_ok=True)
                np.savez(
                    path,
                    mu_edges=mu_edges,
                    sig_edges=sig_edges,
                    **st,
                    **{f"tok_{k}": np.concatenate(v) for k, v in samples.items()},
                )
                print(
                    f"{size} latent {name} traj {traj}: {int(st['n'][0])} tokens/component",
                    flush=True,
                )
            # Per-(component, channel) std of the posterior mean over the split.
            parts = [
                load_cache(setup.path(name, f"{size}_latent", t))
                for t in setup.trajectories(name)
            ]
            n = sum(p["n"] for p in parts)[:, None]
            mean = sum(p["mu_sum"] for p in parts) / n
            chan_std = np.sqrt(
                np.maximum(sum(p["mu_sum2"] for p in parts) / n - mean**2, 0)
            )
            chan_std_t = torch.from_numpy(chan_std.astype(np.float32)).to(dev)
            # Pass 2: decoder robustness on the first snapshots of each subset.
            variants = [f"{size}_eps{e:g}" for e in lcfg.perturb_eps] + [
                f"{size}_posterior"
            ]
            for traj in setup.trajectories(name):
                if all(
                    setup.path(name, v, traj).exists()
                    and setup.path(name, v + "_vsrecon", traj).exists()
                    for v in variants
                ):
                    continue
                n_perturb = int(lcfg.perturb_snapshots_per_trajectory)
                times = setup.times(name, traj)[:n_perturb]
                states = setup.states(name, traj, setup.times(name, traj))[:n_perturb]
                fluid = setup.fluid(name, traj)
                geom, feat = gpu_inputs(setup, name, traj, dev)
                accs = {v: setup.accumulator(name) for v in variants}
                accs_ref = {v: setup.accumulator(name) for v in variants}
                gen = torch.Generator(device=dev).manual_seed(
                    int(setup.cfg.seed) * 1000 + traj
                )
                done = []  # (snapshot index, variant, clean recon, perturbed recon)
                lock = setup.lock()
                lock.__enter__()
                for i_s, s in enumerate(states):
                    x = torch.from_numpy(s[None]).to(dev)
                    with torch.no_grad():
                        mu, sig, ctx = encode(model, x, geom, feat, std=True)
                        ref = decode(model, mu, ctx, geom)[0].float().cpu().numpy()
                        _, c, u, v, w = ctx["fold"]
                        # (C*U*V*W, Cl) per-component channel std broadcast over tiles.
                        scale = chan_std_t.repeat_interleave(u * v * w, dim=0)[
                            ..., None, None, None
                        ]
                        for variant in variants:
                            noise = torch.randn(mu.shape, generator=gen, device=dev)
                            if variant.endswith("posterior"):
                                z = mu + sig * noise
                            else:
                                eps = float(variant.split("eps")[1])
                                z = mu + eps * scale * noise
                            rec = decode(model, z, ctx, geom)[0].float().cpu().numpy()
                            done.append((i_s, variant, ref, rec))
                    del x, mu, sig
                    torch.cuda.empty_cache()
                lock.__exit__(None, None, None)
                for i_s, variant, ref, rec in done:
                    accs[variant].add(states[i_s], rec, fluid, times[i_s])
                    accs_ref[variant].add(ref, rec, fluid, times[i_s])
                for variant in variants:
                    accs[variant].save(setup.path(name, variant, traj))
                    accs_ref[variant].save(setup.path(name, variant + "_vsrecon", traj))
                print(f"{size} perturbations {name} traj {traj} done", flush=True)
        del model
        torch.cuda.empty_cache()


def _baseline_traj(args: tuple) -> str:
    """One trajectory of every baseline (a worker process; CPU only)."""
    import torch

    cfg, name, traj, mean, std = args
    torch.set_num_threads(1)
    setup = Setup(cfg)
    variants = {
        v: spec
        for v, spec in baseline_variants(setup.ev.baselines.pool_factors).items()
        if not setup.path(name, v, traj).exists()
    }
    if not variants:
        return f"{name} traj {traj}: cached"
    times = setup.times(name, traj)
    states = setup.states(name, traj, times)
    fluid = setup.fluid(name, traj)
    accs = {v: setup.accumulator(name) for v in variants}
    for t, s in zip(times, states):
        x = to_working(s, fluid, mean, std)
        for v, (method, f) in variants.items():
            rec = from_working(apply_baseline(method, f, x, fluid), fluid, mean, std)
            accs[v].add(s, rec.astype(np.float32), fluid, t)
    for v, acc in accs.items():
        acc.save(setup.path(name, v, traj))
    return f"{name} traj {traj}: {len(variants)} baselines"


def stage_baselines(setup: Setup) -> None:
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context

    import torch

    model = load_ae(next(iter(setup.ev.models.values())), torch.device("cpu"))
    mean = model.state_mean.numpy().astype(np.float64)
    std = model.state_std.numpy().astype(np.float64)
    jobs = [
        (setup.cfg, name, traj, mean, std)
        for name in setup.ev.datasets
        for traj in setup.trajectories(name)
    ]
    with ProcessPoolExecutor(4, mp_context=get_context("forkserver")) as pool:
        for msg in pool.map(_baseline_traj, jobs):
            print(msg, flush=True)


def stage_pod(setup: Setup, dev: Any) -> None:
    """Per-tile POD, leave one trajectory out, shared over u, v, w."""
    import torch

    pcfg = setup.ev.baselines.pod
    bulk = pathlib.Path(pcfg.bulk_dir)
    bulk.mkdir(parents=True, exist_ok=True)
    model = load_ae(setup.ev.models.B, torch.device("cpu"))
    mean = model.state_mean.numpy().astype(np.float64)
    std = model.state_std.numpy().astype(np.float64)
    dim = int(np.prod(TILE))
    # Coefficients per tile: the latent value counts of B (8x) and S (16x).
    n_list = {f"pod_tile_r{r}_{dim // r}": dim // r for r in (8, 16)}
    for name in setup.ev.datasets:
        trajs = list(setup.trajectories(name))
        if all(setup.path(name, v, t).exists() for v in n_list for t in trajs):
            continue
        # Gram matrix of fit tiles per trajectory (float64 on the GPU).
        grams = []
        for traj in trajs:
            gpath = bulk / f"gram_{name}_traj{traj:02d}.npy"
            if not gpath.exists():
                rng = np.random.default_rng([int(setup.cfg.seed), 7, traj])
                eval_t = set(setup.times(name, traj))
                t_len = setup.data[name]._traj_lengths[traj]
                pool_t = [t for t in range(t_len) if t not in eval_t]
                fit_t = sorted(
                    rng.choice(
                        pool_t,
                        min(len(pool_t), int(pcfg.fit_snapshots_per_trajectory)),
                        replace=False,
                    ).tolist()
                )
                fluid = setup.fluid(name, traj)
                g = torch.zeros(dim, dim, dtype=torch.float64, device=dev)
                count = 0
                for s in setup.states(name, traj, fit_t):
                    rows = tiles_of(to_working(s, fluid, mean, std))
                    pick = rng.choice(
                        len(rows),
                        min(len(rows), int(pcfg.tiles_per_snapshot)),
                        replace=False,
                    )
                    r = torch.from_numpy(rows[pick]).to(dev, torch.float64)
                    g += r.T @ r
                    count += len(pick)
                np.save(gpath, (g / count).cpu().numpy().astype(np.float32))
                np.save(bulk / f"count_{name}_traj{traj:02d}.npy", np.array(count))
                print(f"pod {name}: gram of traj {traj} from {count} tiles", flush=True)
            grams.append(gpath)
        counts = [float(np.load(bulk / f"count_{name}_traj{t:02d}.npy")) for t in trajs]
        total = np.zeros((dim, dim))
        for gpath, c in zip(grams, counts):
            total += np.load(gpath).astype(np.float64) * c
        for traj, gpath, c in zip(trajs, grams, counts):
            if all(setup.path(name, v, traj).exists() for v in n_list):
                continue
            fluid = setup.fluid(name, traj)
            times = setup.times(name, traj)
            states = setup.states(name, traj, times)
            g = (total - np.load(gpath).astype(np.float64) * c) / (sum(counts) - c)
            recs: dict[str, list] = {}
            captured = {}
            with setup.lock():
                evals, evecs = torch.linalg.eigh(
                    torch.from_numpy(g).to(dev, torch.float32)
                )
                for variant, n_modes in n_list.items():
                    basis = evecs[:, -n_modes:].contiguous()  # (dim, n_modes)
                    captured[variant] = float(evals[-n_modes:].sum() / evals.sum())
                    recs[variant] = []
                    for s in states:
                        x = to_working(s, fluid, mean, std)
                        rows = torch.from_numpy(tiles_of(x).astype(np.float32)).to(dev)
                        rec = ((rows @ basis) @ basis.T).cpu().numpy()
                        recs[variant].append(untile(rec, x.shape) * fluid)
                    del basis
                del evecs, evals
                torch.cuda.empty_cache()
            for variant, n_modes in n_list.items():
                acc = setup.accumulator(name)
                for t, s, rec in zip(times, states, recs[variant]):
                    acc.add(
                        s,
                        from_working(rec, fluid, mean, std).astype(np.float32),
                        fluid,
                        t,
                    )
                acc.d["energy_captured"] = np.float64(captured[variant])
                acc.save(setup.path(name, variant, traj))
                print(
                    f"pod {name} traj {traj} {n_modes} modes: fit energy captured "
                    f"{captured[variant]:.4f}",
                    flush=True,
                )


def stage_timing(setup: Setup, dev: Any) -> None:
    """Wall time and peak memory of encode / decode per model, mode and size."""
    import gc

    import torch
    from eval_common import expand

    tcfg = setup.ev.timing
    out_path = setup.out / "timing.json"
    results = json.loads(out_path.read_text()) if out_path.exists() else {}
    name = str(tcfg.reference)
    state = setup.states(name, 0, [0])[0]
    fluid = setup.fluid(name, 0)
    sizes = [("reference", fluid.shape)] + [
        (f"{n}x{n}", (fluid.shape[0], int(n), int(n))) for n in tcfg.sizes_xy
    ]
    for size, model_dir in setup.ev.models.items():
        model = load_ae(model_dir, dev)
        torch.cuda.synchronize()
        weights_mb = torch.cuda.memory_allocated() / 2**20
        for variant, (mode, halo) in setup.ev.modes.items():
            key = f"{size}_{variant}"
            if key in results and results[key].get("done"):
                continue
            set_mode(model, mode, halo)
            entries, failed = [], False
            for label, shape in sizes:
                if failed:
                    entries.append(
                        {
                            "domain": label,
                            "grid": list(shape),
                            "status": "skipped (smaller domain ran out of memory)",
                        }
                    )
                    continue
                reps = [int(np.ceil(n / m)) for n, m in zip(shape, fluid.shape)]
                s = np.tile(state, [1] + reps)[:, : shape[0], : shape[1], : shape[2]]
                f = np.tile(fluid, reps)[: shape[0], : shape[1], : shape[2]]
                x = torch.from_numpy(np.ascontiguousarray(s[None])).to(dev)
                geom = expand(torch.from_numpy(f.astype(np.float32)), 1, dev)
                with torch.no_grad():
                    feat = model._sdf_features(geom)
                entry = {
                    "domain": label,
                    "grid": list(shape),
                    "cells": int(np.prod(shape)),
                }
                for mib in [None] + list(
                    setup.ev.fallback_max_internal_batchsize[mode]
                ):
                    model.ae.max_internal_batchsize = mib
                    try:
                        entry |= _time_one(
                            model, x, geom, feat, int(tcfg.warmup), int(tcfg.repeats)
                        )
                        entry["max_internal_batchsize"] = mib
                        entry["status"] = "ok"
                    except torch.OutOfMemoryError:
                        entry["status"] = "out of memory"
                    if entry["status"] == "ok":
                        break
                    model._branch_cache = None
                    gc.collect()
                    torch.cuda.empty_cache()
                failed = entry["status"] != "ok"
                entries.append(entry)
                print(
                    f"{key} {label}: {entry.get('status')} "
                    f"enc {entry.get('encode_s', float('nan')):.3f} s dec {entry.get('decode_s', float('nan')):.3f} s "
                    f"peak {entry.get('peak_mb', float('nan')):.0f} MB (mib {entry.get('max_internal_batchsize')})",
                    flush=True,
                )
                del x, geom, feat
                model._branch_cache = None
                torch.cuda.empty_cache()
            results[key] = {
                "weights_mb": weights_mb,
                "entries": entries,
                "done": True,
                "device": torch.cuda.get_device_name(dev),
            }
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(results, indent=2))
        del model
        torch.cuda.empty_cache()


def _time_one(
    model: Any, x: Any, geom: Any, feat: Any, warmup: int, repeats: int
) -> dict:
    import torch

    def once() -> tuple[float, float, float]:
        model._branch_cache = None
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        gf = model._branch_features(geom, feat, x)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        lat, _, ctx = encode(model, x, geom, feat)  # branch features cached
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        rec = decode(model, lat, ctx, geom)
        torch.cuda.synchronize()
        t3 = time.perf_counter()
        del gf, lat, ctx, rec
        return t1 - t0, t2 - t1, t3 - t2

    with torch.no_grad():
        for _ in range(warmup):
            once()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        times = np.array([once() for _ in range(repeats)])
        peak = torch.cuda.max_memory_allocated()
    med = np.median(times, axis=0)
    return {
        "geometry_s": float(med[0]),
        "encode_s": float(med[1]),
        "decode_s": float(med[2]),
        "times_s": times.tolist(),
        "peak_mb": peak / 2**20,
        "peak_above_inputs_mb": (peak - base) / 2**20,
    }


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------


def model_info(model_dir: str) -> dict:
    """Parameter counts (from the built model) and latent shape of one tile."""
    import torch

    model = load_ae(model_dir, torch.device("cpu"))
    count = lambda m: int(sum(p.numel() for p in m.parameters()))  # noqa: E731
    x = torch.zeros(1, 3, *TILE)
    geom = torch.ones(1, *TILE)
    with torch.no_grad():
        lat, _, _ = encode(model, x, geom, None)
    shape = list(lat.shape[1:])
    return {
        "params": {
            "encoder": count(model.ae.encoder),
            "decoder": count(model.ae.decoder),
            "geometry_branch": count(model.geometry_branch),
            "total": count(model),
        },
        "tile_shape": list(TILE),
        "latent_tile_shape": shape,
        "values_per_tile_in": int(np.prod(TILE)),
        "values_per_tile_latent": int(np.prod(shape)),
        "compression_ratio": float(np.prod(TILE) / np.prod(shape)),
    }


def stage_summarize(setup: Setup) -> dict:
    ev = setup.ev
    summary: dict[str, Any] = {
        "models": {
            s: model_info(d) | {"model_dir": str(d)} for s, d in ev.models.items()
        },
        "deployed": {s: deployed_info(d) for s, d in (ev.deployed or {}).items()},
        "settings": OmegaConf.to_container(ev, resolve=True),
        "datasets": {},
    }
    positions, slices = [], []
    for name in ev.datasets:
        trajs = list(setup.trajectories(name))
        variants = sorted(p.name for p in (setup.cache / name).iterdir() if p.is_dir())
        variants = [
            v
            for v in variants
            if not v.endswith("_latent")
            and all(setup.path(name, v, t).exists() for t in trajs)
        ]
        parts = {
            v: [load_cache(setup.path(name, v, t)) for t in trajs] for v in variants
        }
        ref = next(v for v in variants if not v.endswith("_vsrecon"))
        speed_range, source = setup.speed_range(name, parts[ref])
        u_in = [setup.inflow(name, t) for t in trajs]
        ds_sum: dict[str, Any] = {
            "speed_range_m_s": speed_range,
            "speed_range_source": source,
            "trajectories": len(trajs),
            "snapshots": [len(setup.times(name, t)) for t in trajs],
            "grids": [list(setup.data[name].grid_shape(t)) for t in trajs],
            "variants": {},
        }
        for v in variants:
            inflows = [u[np.asarray(p["times"], int)] for u, p in zip(u_in, parts[v])]
            if v.endswith("_vsrecon"):
                # Error against the unperturbed reconstruction: its own range.
                rng_v = max(float(p["speed_max"]) for p in parts[v]) - min(
                    float(p["speed_min"]) for p in parts[v]
                )
            else:
                rng_v = speed_range
            vs = variant_summary(parts[v], inflows, rng_v)
            if "energy_captured" in parts[v][0]:
                vs["pod_energy_captured"] = [
                    float(p["energy_captured"]) for p in parts[v]
                ]
            if "max_internal_batchsize" in parts[v][0]:
                vs["max_internal_batchsize"] = sorted(
                    {int(p["max_internal_batchsize"]) for p in parts[v]}
                )
            ds_sum["variants"][v] = vs
            total = combine(parts[v])
            positions.append((name, v, total))
            spath = setup.cache / name / v / "slice.npy"
            if spath.exists():
                slices.append((name, v, np.load(spath)))
        summary["datasets"][name] = ds_sum
    summary["latent"] = latent_summary(setup)
    out = setup.out
    out.mkdir(parents=True, exist_ok=True)
    _write_positions(positions, out / "tile_position.nc")
    _write_slices(slices, setup, out / "seam_slices.nc")
    with open(out / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=_native)
    write_main_baseline(summary, out / "main_baseline.json")
    print(f"summary written to {out}")
    return summary


def deployed_info(model_dir: str) -> dict:
    """Spatial mode and adaptation of a stepper checkpoint (from its config)."""
    cfg = OmegaConf.load(pathlib.Path(model_dir) / "config.yaml")
    arch = cfg.architecture
    lora = cfg.get("lora") or {}
    return {
        "model_dir": str(model_dir),
        "spatial_mode": str(arch.spatial_mode),
        "halo_size": int(arch.halo_size),
        "method": str(cfg.get("method")),
        "lora_rank": lora.get("rank"),
        "lora_alpha": lora.get("alpha"),
        "lora_target_preset": lora.get("target_preset"),
        "trainable_modules": list(cfg.get("trainable_modules") or []),
        "periodic_y": True,
    }


def write_main_baseline(summary: dict, path: pathlib.Path) -> None:
    """The main-text baseline row: per dataset the best 8x baseline by nRMSE
    (for Barcelona not POD, which is fitted on the same geometry there), mean
    and population std across trajectories."""
    out = {}
    for name, ds in summary["datasets"].items():
        cands = {
            v: m
            for v, m in ds["variants"].items()
            if "_r8_" in v
            and "nrmse_uvw" in m["traj"]
            and not (name == "barcelona" and v.startswith("pod"))
        }
        v = min(cands, key=lambda k: cands[k]["traj"]["nrmse_uvw"]["mean"])
        t = cands[v]["traj"]
        method = BASELINE_NAMES[v.split("_r8_")[0]]
        label = f"{method}, 8x"
        if name == "barcelona":
            label += " (best 8x baseline not fitted on this geometry)"
        out[name] = {
            "label": label,
            "variant": v,
            "cr": 8,
            "n_snapshots": cands[v]["num_snapshots"],
            "nrmse_pct": [100 * t["nrmse_uvw"]["mean"], 100 * t["nrmse_uvw"]["std"]],
            "rel_l2_w_pct": [100 * t["rel_l2_w"]["mean"], 100 * t["rel_l2_w"]["std"]],
            "rho_E": [t["rho_E"]["mean"], t["rho_E"]["std"]],
        }
    path.write_text(json.dumps(out, indent=2))


BASELINE_NAMES = {
    "pool_fluid_linear": "pool + trilinear (fluid-weighted)",
    "pool_linear": "pool + trilinear",
    "pool_cubic": "pool + tricubic",
    "dct_tile": "DCT low-pass per tile",
    "dct_domain": "DCT low-pass per domain",
    "pod_tile": "POD per tile",
}


def _native(x: Any) -> Any:
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    raise TypeError(type(x))


def _write_positions(positions: list, path: pathlib.Path) -> None:
    """Mean squared error (over u, v, w) and fluid-cell count per in-tile
    position, for the full tiles and the zero-padded partial tiles."""
    names = sorted({p[0] for p in positions})
    if path.exists():
        path.unlink()
    for i, name in enumerate(names):
        rows = [p for p in positions if p[0] == name and "pos_count_partial_x" in p[2]]
        if not rows:
            continue
        data = {}
        for kind in ("full", "partial_y", "partial_x"):
            cnt = np.stack([r[2][f"pos_count_{kind}"] for r in rows])
            sse = np.stack([r[2][f"pos_sse_{kind}"].sum(axis=0) for r in rows])
            dims = ("variant", "tz", "ty", "tx")
            data[f"mse_{kind}"] = (dims, sse / np.maximum(3 * cnt, 1))
            data[f"count_{kind}"] = (dims, cnt)
        xr.Dataset(
            data,
            coords={"variant": [r[1] for r in rows]},
            attrs={
                "definition": "squared error per in-tile position, mean over u, v, w and fluid cells [m2/s2]"
            },
        ).to_netcdf(path, group=name, mode="a" if path.exists() else "w")


def _write_slices(slices: list, setup: Setup, path: pathlib.Path) -> None:
    if path.exists():
        path.unlink()
    for i, name in enumerate(sorted({s[0] for s in slices})):
        rows = [s for s in slices if s[0] == name]
        fluid = setup.fluid(name, 0)
        level = int(
            np.argmin(np.abs(4.0 * np.arange(fluid.shape[0]) + 2.0 - SEAM_LEVEL_M))
        )
        xr.Dataset(
            {
                "error": (
                    ("variant", "component", "y", "x"),
                    np.stack([r[2] for r in rows]),
                ),
                "fluid": (("y", "x"), fluid[level].astype(np.int8)),
            },
            coords={"variant": [r[1] for r in rows], "component": ["u", "v", "w"]},
            attrs={
                "height_m": 4.0 * level + 2.0,
                "traj": 0,
                "snapshot": setup.times(name, 0)[len(setup.times(name, 0)) // 2],
            },
        ).to_netcdf(path, group=name, mode="a" if path.exists() else "w")


def latent_summary(setup: Setup) -> dict:
    """Latent statistics per model and dataset; arrays go to latent.nc."""
    out: dict[str, Any] = {}
    groups = []
    for size in setup.ev.models:
        for name in setup.ev.datasets:
            paths = [
                setup.path(name, f"{size}_latent", t) for t in setup.trajectories(name)
            ]
            if not all(p.exists() for p in paths):
                continue
            parts = [load_cache(p) for p in paths]
            st = latent_statistics(parts)
            groups.append((f"{size}_{name}", st))
            out[f"{size}_{name}"] = {k: v for k, v in st.items() if np.ndim(v) == 0}
    path = setup.out / "latent.nc"
    if path.exists():
        path.unlink()
    for i, (g, st) in enumerate(groups):
        dims = {
            "channel_mean": ("component", "channel"),
            "channel_var": ("component", "channel"),
            "posterior_var": ("component", "channel"),
            "kl_per_channel": ("component", "channel"),
            "mu_hist": ("component", "mu_bin"),
            "logsig_hist": ("component", "sig_bin"),
            "z_hist": ("z_bin",),
            "binned": ("height", "solid_bin", "stat"),
        }
        xr.Dataset(
            {k: (d, st[k]) for k, d in dims.items()},
            coords={
                "mu_edges": ("mu_edge", st["mu_edges"]),
                "sig_edges": ("sig_edge", st["sig_edges"]),
                "z_edges": ("z_edge", st["z_edges"]),
                "solid_edges": ("solid_edge", st["solid_edges"]),
                "height": st["heights"],
                "component": ["u", "v", "w"],
                "stat": ["energy", "spread", "count"],
            },
        ).to_netcdf(path, group=g, mode="w" if i == 0 else "a")
    return out


ACTIVE_VAR = 0.01  # active latent channel: Var_x(posterior mean) > 0.01 (Burda et al.)


def latent_statistics(parts: list[dict]) -> dict:
    """Channel moments, KL, active channels and binned token energy (pure numpy)."""
    n = sum(p["n"] for p in parts)[:, None]  # (C, 1)
    mean = sum(p["mu_sum"] for p in parts) / n  # (C, Cl)
    var = np.maximum(sum(p["mu_sum2"] for p in parts) / n - mean**2, 0)
    post_var = sum(p["var_sum"] for p in parts) / n
    kl = sum(p["kl_sum"] for p in parts) / n
    mu_hist = sum(p["mu_hist"] for p in parts)
    sig_hist = sum(p["logsig_hist"] for p in parts)
    tok = {
        k: np.concatenate([p[f"tok_{k}"] for p in parts])
        for k in ("mu", "comp", "height", "solid", "inside", "sigma")
    }
    # Standardise each sampled token by its component's channel mean / std.
    mu = tok["mu"].astype(np.float64)
    c = tok["comp"].astype(int)
    zst = (mu - mean[c]) / np.sqrt(np.maximum(var[c], 1e-12))
    z_edges = np.linspace(-6, 6, 121)
    z_hist = np.histogram(zst.ravel(), z_edges)[0].astype(np.float64)
    energy = (mu**2).mean(axis=1)  # second moment of the raw posterior mean per token
    dev2 = ((mu - mean[c]) ** 2).mean(axis=1)  # spread about the channel means
    full = tok["inside"] >= 0.999
    solid_edges = np.array([0.0, 1e-9, 0.1, 0.25, 0.5, 1.0])
    heights = np.unique(tok["height"])
    bins = np.digitize(tok["solid"], solid_edges[1:-1], right=False)
    binned = np.full(
        (len(heights), len(solid_edges) - 1, 3), np.nan
    )  # energy, dev2, count
    for i, h in enumerate(heights):
        for b in range(len(solid_edges) - 1):
            sel = full & (tok["height"] == h) & (bins == b)
            if sel.sum() >= 10:
                binned[i, b] = [energy[sel].mean(), dev2[sel].mean(), sel.sum()]
    active = var > ACTIVE_VAR
    return {
        "channel_mean": mean,
        "channel_var": var,
        "posterior_var": post_var,
        "kl_per_channel": kl,
        "mu_hist": mu_hist,
        "mu_edges": parts[0]["mu_edges"],
        "logsig_hist": sig_hist,
        "sig_edges": parts[0]["sig_edges"],
        "z_hist": z_hist,
        "z_edges": z_edges,
        "binned": binned,
        "solid_edges": solid_edges,
        "heights": heights.astype(float),
        "active_fraction": float(active.mean()),
        "active_fraction_any_component": float(active.any(axis=0).mean()),
        "kl_mean": float(kl.mean()),
        "kl_total_per_token": float(kl.sum(axis=1).mean()),
        "posterior_std_median": float(np.median(np.sqrt(post_var))),
        "channel_std_median": float(np.median(np.sqrt(var))),
        "channel_mean_abs_median": float(np.median(np.abs(mean))),
        "num_tokens": float(n.sum()),
        "kl_top10pct_share": float(
            np.sort(kl.ravel())[::-1][: max(1, kl.size // 10)].sum() / kl.sum()
        ),
    }


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def run(cfg: DictConfig) -> dict | None:
    import faulthandler
    import signal

    import torch

    faulthandler.register(signal.SIGUSR1)  # `kill -USR1 <pid>` dumps the stack

    from eval_common import device

    stages = list(cfg.autoencoder_ablation.stages)
    setup = Setup(cfg)
    torch.manual_seed(int(cfg.seed))
    gpu = {"modes", "deployed", "latent", "timing", "pod"} & set(stages)
    dev = device(cfg.device) if gpu else torch.device("cpu")
    if "modes" in stages:
        stage_modes(setup, dev)
    if "deployed" in stages:
        stage_deployed(setup, dev)
    if "latent" in stages:
        stage_latent(setup, dev)
    if "baselines" in stages:
        stage_baselines(setup)
    if "pod" in stages:
        stage_pod(setup, dev)
    if "timing" in stages:
        stage_timing(setup, dev)
    if "summarize" in stages:
        return stage_summarize(setup)
    return None


@hydra.main(  # type: ignore[misc, unused-ignore]
    version_base=None, config_path="configs", config_name="scales"
)
def main(cfg: DictConfig) -> None:
    run(cfg)


if __name__ == "__main__":
    main()
